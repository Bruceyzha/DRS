import argparse
import torch
import torch.distributed as dist

parser = argparse.ArgumentParser()

parser.add_argument('--train',type=bool,default=False)
parser.add_argument('--outlier',type=bool,default=False)
parser.add_argument('--lambda_val',type=int,default = 10)
parser.add_argument('--batch_size',type=int,default = 10)
parser.add_argument('--rank',type=int,default = 0)
parser.add_argument('--ps_ip',type=str,default = '0.0.0.0')
parser.add_argument('--manager_port',type=int,default = 29501)
parser.add_argument('--log_path', type=str, default='../log', help="default path is ../log")
parser.add_argument('--time_stamp', type=str, default='logs')
parser.add_argument('--partition', type=int, default=100)
parser.add_argument('--descriptor', type=str, default='gpu_partition')
parser.add_argument('--model_type', type=int,default=0) 
parser.add_argument('--baseline', type=bool, default=False)
parser.add_argument('--episode', type=int, default=1)
parser.add_argument('--dynamic_tenant', action='store_true', help='Enable dynamic tenant management')
#DRL
parser.add_argument('--num_models', type=int, default=0)
parser.add_argument('--hidden_size', type=int, default=256)
parser.add_argument('--actor_learning_rate', type=int, default=0.0001)
parser.add_argument('--critic_learning_rate', type=int, default=0.0001)
parser.add_argument('--gamma', type=int, default=0.98)
parser.add_argument('--tau', type=int, default=0.005)
parser.add_argument('--convergence_threshold', type=float, default=0.05)
parser.add_argument('--performance_threshold', type=float, default=-0.2)
parser.add_argument('--online_learning', type=bool, default=True)
parser.add_argument('--run_inference_after_train', type=bool, default=False)

args = parser.parse_args()

