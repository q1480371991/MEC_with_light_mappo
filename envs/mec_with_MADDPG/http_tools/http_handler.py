import os
import time

from flask import Flask, request, jsonify

# http 消息接收代码 通过server.run()启动
from utils.iperf_tools import iperf_client

server = Flask(__name__)


@server.route('/msg', methods=['GET'])
def msg():
    name = request.args.get('name')
    if name:
        return jsonify({'message': 'Hello, ' + name + '!'})
    else:
        return jsonify({'error': 'Name parameter is missing.'}), 400


@server.route('/strategy', methods=['GET'])
def strategy():
    print()
    print(f'get http msg at: {real_time()}')
    strategy = request.args.get('strategy')
    txPower = request.args.get('txPower')
    task_size = request.args.get('size')
    addr = request.args.get('addr')
    if strategy == '0':
        if float(task_size) > 0:
            print(f'before get tr delay at : {real_time()}')
            delay = _transmit_task(task_size, addr)
            print(f'after get tr delay at : {real_time()}')
            print()
        else:
            delay = 0


        return jsonify({'delay': delay})

def real_time():
    # 将时间戳转换为本地时间元组
    local_time = time.localtime(time.time())

    # 将时间元组转换为可读格式
    readable_time = time.strftime('%Y-%m-%d %H:%M:%S', local_time)
    return readable_time

# iw工具控制station的功率/最大带宽
# 10dBm如下
# iw dev sta1-wlan0 set txpower fixed 1000
def _set_tx_power(power):
    '''
    :param power: 发射功率 * 10 = dBm ,范围在[1~20]
    :return:
    '''
    power = int(power) * 10

    os.system('iw dev {}-wlan0 set txpower fixed {power}')

    return


def _transmit_task(task_size, target_ip="127.0.0.1", txPower=0):
    '''
    :param task_size: 任务大小 MB
    :param txPower: 传输功率 dbm
    :return:
    '''

    # 设置功率/带宽
    # cmd('iw '）
    # 换算 Mbits换算MBytes
    task_size = float(task_size) / 8

    # 发送数据
    task_size = str(task_size) + "M"
    tr_delay = iperf_client(target_ip, task_size)
    return tr_delay

if __name__ == '__main__':
    server.run(host='0.0.0.0', threaded=True)

