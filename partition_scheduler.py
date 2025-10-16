import numpy as np
import torch
import logging
import time
import os
from argParser import args
from multiprocessing.managers import BaseManager
from DDPG import DDPGAgent,ddpg_inference,ddpg_train
from torch.multiprocessing import Queue
class GPUEnv:
    def __init__(self,num_models, infer_queue,partition_queue):
        self.num_models = num_models
        self.gpu_partition = np.zeros(num_models)
        self.queue_length = np.zeros(num_models)
        self.average_jct = np.zeros(num_models) 
        self.latency = np.zeros(num_models)
        self.batch_size = np.zeros(num_models)
        self.init_latency = np.zeros(num_models)
        self.partition_queue = partition_queue
        self.infer_queue = infer_queue
        self.action_size = self.num_models
        self.state_size = 4

    def reset(self):
        self.gpu_partition = np.zeros(self.num_models)
        self.queue_length = np.zeros(self.num_models)
        self.average_jct = np.zeros(self.num_models)
        self.batch_size = np.zeros(self.num_models)
        self.latency = np.zeros(self.num_models)
        
        initial_state = np.concatenate([self.latency,self.queue_length, self.average_jct,self.batch_size])
        
        initial_state = torch.from_numpy(initial_state).float()

        return initial_state
    
    def normalize_state(self):
        queue_length = self.queue_length
        safe_batch_size = np.maximum(self.batch_size, 1e-8)

        average_jct = np.divide(self.average_jct, safe_batch_size, out=np.zeros_like(self.average_jct), where=self.batch_size != 0)
        latency = np.divide(self.latency, safe_batch_size, out=np.zeros_like(self.latency), where=self.batch_size != 0)

        if not hasattr(self, 'queue_min'):
            self.queue_min = np.zeros(self.num_models)
            self.queue_max = np.ones(self.num_models) * 220
            self.jct_min = np.zeros(self.num_models)
            self.jct_max = np.ones(self.num_models) * 10
            self.batch_min = np.zeros(self.num_models)
            self.batch_max = np.ones(self.num_models) * 100
            self.latency_min = np.zeros(self.num_models)
            self.latency_max = np.ones(self.num_models) * 3

        self.queue_min = np.minimum(self.queue_min, queue_length)
        self.queue_max = np.maximum(self.queue_max, queue_length)
        self.jct_min = np.minimum(self.jct_min, average_jct)
        self.jct_max = np.maximum(self.jct_max, average_jct)
        self.batch_min = np.minimum(self.batch_min, self.batch_size)
        self.batch_max = np.maximum(self.batch_max, self.batch_size)
        self.latency_min = np.minimum(self.latency_min, latency)
        self.latency_max = np.maximum(self.latency_max, latency)

        queue_norm = np.clip((queue_length - self.queue_min) / (self.queue_max - self.queue_min + 1e-6), 0, 1)
        jct_norm = np.clip((average_jct - self.jct_min) / (self.jct_max - self.jct_min + 1e-6), 0, 1)
        batch_norm = np.clip((self.batch_size - self.batch_min) / (self.batch_max - self.batch_min + 1e-6), 0, 1)
        latency_norm = np.clip((latency - self.latency_min) / (self.latency_max - self.latency_min + 1e-6), 0, 1)

        state_norm = np.concatenate([latency_norm, queue_norm, jct_norm, batch_norm])
        state_norm = np.nan_to_num(state_norm, nan=0.0, posinf=1.0, neginf=0.0)

        return torch.from_numpy(state_norm).float()
    
    def step(self,action):
        action = action.tolist()
        new_partition = self.ratio2partition(action[:self.num_models])
        for i in range(args.num_models):
            self.partition_queue[i].put(new_partition[i])
        self.reset()
        for i in range(0,self.num_models):
            self.gpu_partition[i] = new_partition[i]
        start_time = time.time()
        times = np.zeros(self.num_models)
        while True:
            for i in range(self.num_models):
                if not self.infer_queue[i].empty():
                    times[i] += 1
                    data = self.infer_queue[i].get()
                    data = [0 if np.isnan(x) else x for x in data]
                    self.queue_length[i] = data[0]
                    self.latency[i]     += data[1]*data[3]
                    self.average_jct[i] += data[2]*data[3]
                    self.batch_size[i]  += data[3]
            end_time = time.time()
            if end_time - start_time > 2:
                break
        self.batch_size = np.divide(self.batch_size, times, out=np.zeros_like(self.batch_size), where=times != 0)
        state = self.normalize_state()
        reward = self.compute_reward()
        done = False
        if all(x == 0 for x in self.batch_size):
            for i in range(args.num_models):
                self.partition_queue[i].put('done')
            done = True
        return state,reward,done,None
    
    def compute_reward(self):
        reward = np.sum(self.batch_size[:self.num_models]/(2/self.init_latency[:self.num_models]))
        for i in range(len(self.queue_length)):
            current_element = self.queue_length[i]
            sum_of_others = sum(self.queue_length) - current_element
            if current_element > sum_of_others:
                reward = reward*0.8
                break
        return reward
    
    def init_partition(self):
        logging.info("client start receiving")
        
        init_partition = []

        while len(init_partition) < self.num_models:
            for i in range(self.num_models):
                if not self.infer_queue[i].empty():
                    tmp_time = self.infer_queue[i].get()
                    init_partition.append(tmp_time) 

        rounded_percentages = self.ratio2partition(init_partition, init=True)

        for i in range(self.num_models):
            self.partition_queue[i].put(rounded_percentages[i])
    
    def ratio2partition(self,ratio,init = False):
        total = sum(ratio)
        rounded_percentages = []
        if total == 0:
            rounded_percentages = [33,33,34]
        else:
            percentages = [(x / total) * 100 for x in ratio]
            rounded_percentages = [int(perc) for perc in percentages]
        if sum(rounded_percentages) != 100:
            difference = 100 - sum(rounded_percentages)
            index_of_max = rounded_percentages.index(max(rounded_percentages))
            rounded_percentages[index_of_max] += difference
        for i in range(0,self.num_models):
            if init == True:
                self.init_latency[i] = ratio[i]
            self.gpu_partition[i] = rounded_percentages[i]
        return rounded_percentages

    def add_tenant(self, rank, model_type):
        """Dynamically adds a new tenant."""
        self.num_models += 1
        
        self.action_size = self.num_models
        self.state_size = 4 * self.num_models 

        self.gpu_partition = np.append(self.gpu_partition, 0)
        self.queue_length = np.append(self.queue_length, 0)
        self.average_jct = np.append(self.average_jct, 0)
        self.latency = np.append(self.latency, 0)
        self.batch_size = np.append(self.batch_size, 0)
        self.init_latency = np.append(self.init_latency, 0) 

        if hasattr(self, 'queue_min'):
            self.queue_min = np.append(self.queue_min, 0)
            self.queue_max = np.append(self.queue_max, 220) 
            self.jct_min = np.append(self.jct_min, 0)
            self.jct_max = np.append(self.jct_max, 10) 
            self.batch_min = np.append(self.batch_min, 0)
            self.batch_max = np.append(self.batch_max, 100) 
            self.latency_min = np.append(self.latency_min, 0)
            self.latency_max = np.append(self.latency_max, 3) 

    def remove_tenant(self, rank_to_remove):
        if self.num_models <= 1:
            logging.warning("Cannot remove the last tenant.")
            return

        idx_to_remove = rank_to_remove - 1
        
        self.num_models -= 1
        self.action_size = self.num_models
        self.state_size = 4 * self.num_models

        self.gpu_partition = np.delete(self.gpu_partition, idx_to_remove)
        self.queue_length = np.delete(self.queue_length, idx_to_remove)
        self.average_jct = np.delete(self.average_jct, idx_to_remove)
        self.latency = np.delete(self.latency, idx_to_remove)
        self.batch_size = np.delete(self.batch_size, idx_to_remove)
        self.init_latency = np.delete(self.init_latency, idx_to_remove)

        if hasattr(self, 'queue_min'):
            self.queue_min = np.delete(self.queue_min, idx_to_remove)
            self.queue_max = np.delete(self.queue_max, idx_to_remove)
            self.jct_min = np.delete(self.jct_min, idx_to_remove)
            self.jct_max = np.delete(self.jct_max, idx_to_remove)
            self.batch_min = np.delete(self.batch_min, idx_to_remove)
            self.batch_max = np.delete(self.batch_max, idx_to_remove)
            self.latency_min = np.delete(self.latency_min, idx_to_remove)
            self.latency_max = np.delete(self.latency_max, idx_to_remove)

        logging.info(f"Tenant with rank {rank_to_remove} removed. Num models: {self.num_models}")
        
# Initialize environment and agent
def initiate_channel():
    partitions = [Queue() for _ in range(args.num_models)]
    inference = [Queue() for _ in range(args.num_models)]
    for i in range(args.num_models):
        BaseManager.register(f'get_queue_partition_{i}', callable=lambda i=i: partitions[i])
        BaseManager.register(f'get_queue_inference_{i}', callable=lambda i=i: inference[i])
    manager = BaseManager(address=(args.ps_ip, args.manager_port), authkey=b'queue')

    return manager

logDir = os.path.join(args.log_path, 'logs', args.time_stamp, 'partition_scheduler')
logFile = os.path.join(logDir, 'log')

def init_logging():
    if not os.path.isdir(logDir):
        os.makedirs(logDir, exist_ok=True)

    logging.basicConfig(
                    format='%(asctime)s,%(msecs)d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s',
                    datefmt='%Y-%m-%d:%H:%M:%S',
                    level=logging.INFO,
                    handlers=[
                        logging.FileHandler(logFile, mode='a'),
                        logging.StreamHandler()
                    ])

def initiate_aggregator_setting():
    init_logging()

def check_for_dynamic_changes(env, agent, manager_queue):
    """Checks for and handles dynamic tenant additions or removals."""
    if not manager_queue.empty():
        command, data = manager_queue.get()
        if command == 'add_tenant':
            rank = data['rank']
            model_type = data['model_type']
            logging.info(f"Scheduler received command to add tenant {rank}.")
            env.add_tenant(rank, model_type)
            new_agent = DDPGAgent(env.state_size, env.action_size, [128, 256], args.actor_learning_rate, args.critic_learning_rate, args.gamma, args.tau)

            return env, new_agent
            
        elif command == 'remove_tenant':
            rank = data['rank']
            logging.info(f"Scheduler received command to remove tenant {rank}.")
            env.remove_tenant(rank)
            new_agent = DDPGAgent(env.state_size, env.action_size, [128, 256], args.actor_learning_rate, args.critic_learning_rate, args.gamma, args.tau)
            return env, new_agent
            
    return env, agent

if __name__ == "__main__":
    initiate_aggregator_setting()
    manager = initiate_channel()
    manager.start()
    partitions = []
    infers = []
    for i in range(args.num_models):
        infers.append(getattr(manager, f'get_queue_inference_{i}')())
        partitions.append(getattr(manager, f'get_queue_partition_{i}')()) 
    logging.info("env building")
    env = GPUEnv(args.num_models,infers,partitions)
    env.init_partition()
    
    hidden_size = [128,256]
    agent = DDPGAgent(4*args.num_models, args.num_models, hidden_size, args.actor_learning_rate, args.critic_learning_rate, args.gamma, args.tau)
    
    model_path = './ckpt/ddpg_actor.pth'
    logging.info(f"args.train {args.train}")
    if os.path.exists(model_path) and not args.train:
        logging.info("Loading existing model for inference")
        agent.actor.load_state_dict(torch.load(model_path))
        result = ddpg_inference(agent, env, online_learning=args.online_learning, 
                               performance_threshold=args.performance_threshold)
        
        if result == "switch_to_train":
            logging.info("Switching from inference to training mode due to performance degradation")
            result = ddpg_train(agent, env, convergence_threshold=args.convergence_threshold)
            
            if result == "switch_to_inference":
                logging.info("Switching back to inference mode after training convergence")
                ddpg_inference(agent, env, online_learning=args.online_learning,
                              performance_threshold=args.performance_threshold)
    elif args.train:
        logging.info("Starting training mode")
        result = ddpg_train(agent, env, convergence_threshold=args.convergence_threshold)
        
        if result == "switch_to_inference" or args.run_inference_after_train:
            logging.info("Starting inference after training")
            ddpg_inference(agent, env, online_learning=args.online_learning,
                          performance_threshold=args.performance_threshold)
    else:
        logging.info("No model found, starting training from scratch")
        result = ddpg_train(agent, env)
        
        logging.info("Starting inference after initial training")
        ddpg_inference(agent, env, online_learning=args.online_learning,
                      performance_threshold=args.performance_threshold)
    manager_queue = None
    if args.dynamic_tenant:
        BaseManager.register('get_manager_queue')
        manager_client = BaseManager(address=(args.ps_ip, args.manager_port), authkey=b'queue')
        manager_client.connect()
        manager_queue = manager_client.get_manager_queue()
        logging.info("Scheduler connected to manager queue for dynamic updates.")



