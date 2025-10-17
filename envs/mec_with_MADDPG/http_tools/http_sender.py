import requests
import aiohttp
import asyncio


async def send2msg(ip_addr, **param):
    text = await send_request(ip_addr, path='msg', **param)
    return text


async def send2strategy(ip_addr, port=5000, strategy='JOSN', txPower='test', size='3', host_addr='10.0.1.1'):
    # text = send_request(ip_addr, port, path='strategy', strategy=strategy, txPower=txPower, size=size,
    # addr=local_addr)
    text = None
    if strategy == "0":
        ip_addr, text = await send_request(ip_addr, port, path='strategy',
                                           strategy=strategy,
                                           txPower=txPower,
                                           size=size,
                                           addr=host_addr)
    return ip_addr, text


async def send_request(ip_addr, port=5000, path='msg', **param):
    try:
        url = f'http://{ip_addr}:{port}/{path}'
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=param) as response:
                if response.status == 200:
                    return ip_addr, await response.text()  # 返回 IP 地址和响应内容
                else:
                    print(f"Error: {response.status} for IP {ip_addr}")
                    return ip_addr, None
    except aiohttp.ClientError as e:
        print(f"Error: {e} for IP {ip_addr}")
        return ip_addr, None


# def send_request(ip_addr, port=5000, path='msg', **param):
#     try:
#         url = f'http://{ip_addr}:{port}/{path}'
#         response = requests.get(url, params=param)
#
#         # 检查响应状态码
#         if response.status_code == 200:
#             return response.text
#         else:
#             print("Error:", response.status_code)
#     except requests.exceptions.RequestException as e:
#         print("Error:", e)


if __name__ == '__main__':
    par = {'name': 'john'}

    send2msg('10.0.0.1', **par)
