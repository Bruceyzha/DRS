import os

def kill_gpu_partition_processes():
    cmd_find = "ps -ef | grep gpu_partition | grep -v grep | awk '{{print $2}}'"
    process_ids = os.popen(cmd_find).read().splitlines()

    for pid in process_ids:
        os.system("kill {}".format(pid))
        print(f"Killed process with PID: {pid}")

if __name__ == "__main__":
    kill_gpu_partition_processes()