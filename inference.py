import torch
import numpy as np
import random
import time
import os
import logging
from argParser import args
from multiprocessing.managers import BaseManager
from multiprocessing import Process, Queue
from model_execution import generate_input,forward_prop,get_model
import pynvml
class Tenant:
    def __init__(self,model,partition_queue,inference_queue,request_queue,rank):
        self.model_type = model
        self.partition_queue = partition_queue
        self.inference_queue = inference_queue
        self.request_queue = request_queue
        self.rank = rank
        self.batch_size = 0
        self.recap_dict = {}
        self.partition = 0
        self.old_partition = 0
        self.inference_latency = 0
        self.max_mem = 0
        self.old_latency = 100
        self.old_batch_size = 1
        for i in range(1,11):
            self.recap_dict[i*10] = []
        self.model = get_model(self.model_type)
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    def profiling_inference(self):
        time.sleep(5*self.rank)
        input_tensor = generate_input(self.model_type,32)
        input_tensor = input_tensor.cuda(0)
        mem_before = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        if self.model_type == 3:
                input_lengths = torch.full((input_tensor.size(0),),64,dtype=torch.int)
                with torch.no_grad():
                    output = self.model(input_tensor,input_lengths)
        else:
            with torch.no_grad():
                output = self.model(input_tensor)
        mem_after = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.max_mem = mem_after - mem_before
        logging.info("before {} after {}".format(mem_before,mem_after))
        logging.info("max mem {}".format(self.max_mem))
        torch.cuda.synchronize()
        del input_tensor
        del output
        torch.cuda.empty_cache()
        for i in range(5):#warm up
            input_tensor = generate_input(self.model_type)
            forward_prop(self.model,self.model_type,input_tensor,self.max_mem,self.handle)
        start = time.time()
        for i in range(5):
            input_tensor = generate_input(self.model_type)
            forward_prop(self.model,self.model_type,input_tensor,self.max_mem,self.handle)
        end = time.time()
        latency = (end - start)/5
        del input_tensor
        self.inference_queue.put(latency)
    
    def memory_recap(self,repartition = False):
        if not args.baseline:
            for i in range(1,11):
                if int(self.partition) < i*10:
                    if self.recap_dict[i*10] == []:
                        if repartition == True:
                            self.batch_size = 2
                        else:
                            self.recap_dict[i*10] = [self.batch_size,self.inference_latency]
                    else:
                        if self.inference_latency/self.batch_size < self.recap_dict[i*10][1]/self.recap_dict[i*10][0]:
                            self.recap_dict[i*10][0] = self.batch_size
                            self.recap_dict[i*10][1] = self.inference_latency
                            self.batch_size = int(self.batch_size * 2)
                        else:
                            self.batch_size = self.recap_dict[i*10][0]
                    break
        else:
            if self.inference_latency/self.batch_size < self.old_latency/self.old_batch_size:
                self.old_batch_size = self.batch_size
                self.old_latency = self.inference_latency
                self.batch_size = int(self.batch_size * 2)

    def inference(self):
        request_data = {}
        queue_length = 0
        total_length = 0
        total_time = 0
        output = None
        total_start = time.time()
        exp_finish = False
        while True:
            if not args.baseline:
                if not self.partition_queue.empty():
                    self.old_partition = self.partition
                    self.partition = self.partition_queue.get()
                    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(self.partition)
                    self.memory_recap(True)
            time_stamp = {}
            keys_to_delete = []
            new_arrive = 0
            if not exp_finish:
                while not self.request_queue.empty():
                    tmp_list = self.request_queue.get()
                    if tmp_list == "end":
                        exp_finish = True
                        break
                    else:
                        data = []
                        for _ in range(tmp_list[1]):
                            data.append(generate_input(self.model_type)) 
                        request_data[tmp_list[0]] = data
                    new_arrive += tmp_list[1]
            queue_length += new_arrive
            total_length += new_arrive
            if queue_length > 0:
                start_time = time.time()
                input_tensor = None
                input_data = []
                if self.batch_size == 0:
                    self.batch_size = 2
                if args.baseline:
                    self.batch_size = 8
                if queue_length < self.batch_size:
                    self.batch_size = queue_length

                buffer_length = self.batch_size
                for key,value in request_data.items():
                    if buffer_length != 0:
                        while value:
                            batch = value[:buffer_length]
                            input_data.extend(batch)
                            time_stamp[key] = len(value[:buffer_length])
                            del value[:buffer_length]
                            buffer_length -= len(batch)
                            if buffer_length == 0: 
                                input_tensor = torch.cat(input_data[:self.batch_size], dim = 0)
                                input_data = []
                                break
                    else:
                        break
                    
                    if not value:
                        keys_to_delete.append(key)
                
                for key in keys_to_delete:
                    del request_data[key]
                queue_length -= input_tensor.size(0)
                forward_prop(self.model,self.model_type,input_tensor,self.max_mem,self.handle)
                end_time = time.time()
                time_usage = 0
                self.inference_latency = end_time - start_time
                for key,value in time_stamp.items():
                    time_usage += value * (end_time - key)
                total_time += time_usage
                avg_time = 0
                if input_tensor.size(0) != 0:
                    avg_time = time_usage/input_tensor.size(0)
                del input_tensor
                logging.info("rank {} : sent message {} inference_latency {} avg_time {} {}".format(self.rank,queue_length,self.inference_latency,avg_time,self.batch_size))
                if not args.baseline:
                    self.inference_queue.put([queue_length,self.inference_latency,avg_time,self.batch_size])
                    self.memory_recap()
            if not request_data and exp_finish:
                break

        total_finish = time.time()
        makespam = total_finish - total_start
        avg_jct = total_time/total_length
        logging.info("Model A start the task at {} finish the task at {} makespam is {}, avg_jct is {}".format(total_start,total_finish,makespam,avg_jct))

def request_process(queue, model_type, outlier, lambda_val=10):
    ite = 0
    while ite < 400:
        if outlier == True and ite == 200:
            lambda_val += 40
        num_requests = np.random.poisson(lambda_val) 
        send_time = time.time()
        queue.put((send_time, num_requests))
        ite += 1
        time.sleep(0.5)
    queue.put("end") 
        

    
    # return predicted_classes
logDir = os.path.join(args.log_path, 'logs', args.time_stamp,'inference')
logFile = os.path.join(logDir, 'log_'+str(args.rank))

def init_logging():
    print(logDir)
    if not os.path.isdir(logDir):
        os.makedirs(logDir, mode=0o777, exist_ok=True)

    logging.basicConfig(
                    format='%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s',
                    datefmt='%Y-%m-%d:%H:%M:%S',
                    level=logging.INFO,
                    handlers=[
                        logging.FileHandler(logFile, mode='a'),
                        logging.StreamHandler()
                    ])

def initiate_channel():
    BaseManager.register(f'get_queue_partition_{args.rank-1}')
    BaseManager.register(f'get_queue_inference_{args.rank-1}')
    manager = BaseManager(address=(args.ps_ip, args.manager_port), authkey=b'queue')

    return manager

def run_inference(tenant):
    tenant.inference()

if __name__ == "__main__":
    # setup_seed(args.this_rank)
    partition = None
    infer = None
    init_logging()
    if not args.baseline:
        manager = initiate_channel()
        try:
            manager.connect()
            print("connect!")
        except Exception as e:
            print("unsuccessful")
        partition = getattr(manager, f'get_queue_partition_{args.rank-1}')()
        infer = getattr(manager, f'get_queue_inference_{args.rank-1}')()
    communication_queue = Queue()
    episode = args.episode
    new_tenant = Tenant(args.model_type,partition,infer,communication_queue,args.rank)
    if not args.baseline:
        new_tenant.profiling_inference()
    for i in range(episode):
        logging.info("episode {} start".format(i))
        if not args.baseline:
            while True:
                if not new_tenant.partition_queue.empty():
                    new_tenant.partition = new_tenant.partition_queue.get()
                    new_tenant.old_partition = new_tenant.partition
                    os.environ['CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'] = str(int(new_tenant.partition))
                    break
        logging.info("Ready to start")
        request_proc = Process(target=request_process, args=(communication_queue,args.model_type, args.outlier, args.lambda_val))
        request_proc.start()
        new_tenant.inference()
        request_proc.join()
        # new_tenant.reset()
        torch.cuda.empty_cache()
        if not args.baseline:
            while True:
                if not new_tenant.partition_queue.empty():
                    msg = new_tenant.partition_queue.get()
                    if msg == "done":
                        break
        logging.info("episode {} finish".format(i))
        # new_tenant.reset()

    # manager.shutdown()