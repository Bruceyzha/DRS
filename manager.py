import sys
import time
import random
import os
import subprocess
import datetime
import argparse
from multiprocessing.managers import BaseManager
from multiprocessing import Process, Queue

# --- Argument Parsing ---
parser = argparse.ArgumentParser(description='DRS Manager (Fixed and Dynamic Modes)')
parser.add_argument('--num_inference', type=int, default=2, help='Initial number of inference models')
parser.add_argument('--port', type=int, default=0, help='Port number (0 for random)')
parser.add_argument('--lambda_vals', type=str, default='120,100', help='Lambda values for each model, comma separated')
parser.add_argument('--model_types', type=str, default='0,3', help='Model types, comma separated')
parser.add_argument('--outliers', type=str, default='False,False', help='Outlier flags, comma separated')
parser.add_argument('--descriptor', type=str, default='gpu_partition', help='Experiment descriptor')
parser.add_argument('--dynamic', action='store_true', help='Enable dynamic mode to add/remove tenants at runtime')
parser.add_argument('--train', type=str, default='True', help='Enable training mode for the scheduler (True/False)')
args = parser.parse_args()

# --- Global Config ---
time_stamp = datetime.datetime.fromtimestamp(time.time()).strftime('%m%d_%H%M%S')
port = args.port if args.port > 0 else random.randint(1000, 60000)
log_file = f"partition_log_{args.descriptor}_{time_stamp}.log"

class TenantProcess:
    """Represents a running tenant process."""
    def __init__(self, process, rank, model_type, lambda_val, outlier):
        self.process = process
        self.rank = rank
        self.model_type = model_type
        self.lambda_val = lambda_val
        self.outlier = outlier

def start_tenant_process(rank, num_models, lambda_val, manager_port, time_stamp, model_type, outlier, descriptor):
    """Function to start a single inference.py process."""
    cmd = (
        f'python inference.py --rank={rank} --num_models={num_models} '
        f'--lambda_val={lambda_val} --manager_port={manager_port} --time_stamp={time_stamp} '
        f'--model_type={model_type} --outlier={outlier} --descriptor={descriptor}'
    )
    with open(log_file, 'a') as fout:
        proc = subprocess.Popen(cmd, shell=True, stdout=fout, stderr=fout)
    return proc

def main():
    """Main manager loop."""
    # --- Initial Setup ---
    with open(log_file, 'w') as fout:
        fout.write(f"Manager started in {'DYNAMIC' if args.dynamic else 'FIXED'} mode at {time_stamp}\n")
        fout.write(f"Log file: {log_file}\n")
    print(f"Manager started in {'DYNAMIC' if args.dynamic else 'FIXED'} mode. Log file: {log_file}")

    manager_queue = None
    queue_manager = None
    if args.dynamic:
        manager_queue = Queue()
        BaseManager.register('get_manager_queue', callable=lambda: manager_queue)
        queue_manager = BaseManager(address=('', port), authkey=b'queue')
        queue_manager.start()

    # --- Start Scheduler ---
    scheduler_cmd = (
        f'python partition_scheduler.py --manager_port={port} --num_models={args.num_inference} '
        f'--time_stamp={time_stamp} --descriptor={args.descriptor}'
    )
    if args.dynamic:
        scheduler_cmd += ' --dynamic_tenant'
    if args.train.lower() == 'true':
        scheduler_cmd += f' --train {args.train}'
    print(f"Starting scheduler with command: {scheduler_cmd}")
    with open(log_file, 'a') as fout:
        subprocess.Popen(scheduler_cmd, shell=True, stdout=fout, stderr=fout)
    
    print(f"Scheduler started. Manager listening on port {port}.")
    time.sleep(5) # Give scheduler time to start up

    # --- Start Initial Tenants ---
    active_tenants = {}
    initial_lambdas = [int(x) for x in args.lambda_vals.split(',')]
    initial_models = [int(x) for x in args.model_types.split(',')]
    initial_outliers = [x.lower() == 'true' for x in args.outliers.split(',')]

    for i in range(args.num_inference):
        rank = i + 1
        proc = start_tenant_process(
            rank=rank, num_models=args.num_inference, lambda_val=initial_lambdas[i],
            manager_port=port, time_stamp=time_stamp, model_type=initial_models[i],
            outlier=initial_outliers[i], descriptor=args.descriptor
        )
        active_tenants[rank] = TenantProcess(proc, rank, initial_models[i], initial_lambdas[i], initial_outliers[i])
        print(f"Started initial tenant with rank {rank}.")
        time.sleep(2)

    # --- Main Loop (Dynamic or Fixed) ---
    next_rank = args.num_inference + 1
    try:
        if args.dynamic:
            print("Entering dynamic management loop...")
            while True:
                time.sleep(random.randint(30, 60))
                action = random.choice(['add', 'remove'])

                if action == 'add' and len(active_tenants) < 4:
                    new_model_type = random.choice([0, 1, 2, 3, 4, 5])
                    new_lambda = random.randint(20, 150)
                    new_outlier = random.choice([True, False])
                    
                    print(f"\n>>> Manager: Adding a new tenant (Rank {next_rank})...")
                    manager_queue.put(('add_tenant', {'rank': next_rank, 'model_type': new_model_type}))
                    time.sleep(5) 
                    
                    proc = start_tenant_process(
                        rank=next_rank, num_models=len(active_tenants) + 1, lambda_val=new_lambda,
                        manager_port=port, time_stamp=time_stamp, model_type=new_model_type,
                        outlier=new_outlier, descriptor=args.descriptor
                    )
                    active_tenants[next_rank] = TenantProcess(proc, next_rank, new_model_type, new_lambda, new_outlier)
                    next_rank += 1
                    print(f"<<< Manager: Tenant {next_rank - 1} added.\n")

                elif action == 'remove' and len(active_tenants) > 1: 
                    rank_to_remove = random.choice(list(active_tenants.keys()))
                    tenant_to_remove = active_tenants[rank_to_remove]
                    
                    print(f"\n>>> Manager: Removing tenant with Rank {rank_to_remove}...")
                    manager_queue.put(('remove_tenant', {'rank': rank_to_remove}))
                    time.sleep(5) 
                    
                    tenant_to_remove.process.terminate()
                    tenant_to_remove.process.join()
                    del active_tenants[rank_to_remove]
                    print(f"<<< Manager: Tenant {rank_to_remove} removed.\n")
        else:
            print("Entering fixed mode. All tenants are running. Press Ctrl+C to exit.")
            while True:
                time.sleep(60)

    except KeyboardInterrupt:
        print("\nManager shutting down...")
    finally:
        for rank, tenant in active_tenants.items():
            print(f"Terminating tenant {rank}...")
            tenant.process.terminate()
            tenant.process.join()
        if queue_manager:
            queue_manager.shutdown()
        print("All processes terminated.")

if __name__ == "__main__":
    main()
