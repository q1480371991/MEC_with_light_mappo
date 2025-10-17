'''
依赖环境中的iperf/iperf3工具 sudo apt install iperf/iperf3
'''

import re
import subprocess


def iperf_client(target_ip, data_size='3M'):
    '''
    :param target_ip: 目的 edge server ip
    :param data_size: 数据大小/MBytes
    :return: 传输时间/s
    '''
    iperf_command = ["iperf", "-c", target_ip, "-n", data_size]
    # iperf_command = ["iperf3", "-c", target_ip, "-n", data_size]
    try:
        result = subprocess.run(iperf_command, capture_output=True, text=True, check=True)
        match = re.search(r'\d+\.\d+ sec', result.stdout)
        # print()
        # print(f'result : {result.stdout}')
        if match:
            interval = match.group(0)
            interval = interval.split(' ')[0]
            print()
            print(f'interval : {interval}')
            print()
            return interval
    except subprocess.CalledProcessError as e:
        print("Error running iperf:", e)
    return


if __name__ == '__main__':
    # Example usage
    target_ip = "10.0.0.50"
    data_size = "3M"
    iperf_client(target_ip, data_size)
