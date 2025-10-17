## 引言
项目由虚拟机中部署的mininet分支项目 "mininet-wifi" 及 "containernet-wifi" 和 远程部署的ryu组成
考虑到 ryu 长期缺少维护 至今无法兼容python3.10 而虚拟机的Ubuntu 22.xx 自带python 3.10 为了避免不要的麻烦 将ryu部署在3.9环境中并远程与mininet组件通信
## 虚拟机环境配置
    读者应该保留有虚拟机镜像 如不慎遗失 根据一下网址指引完成环境配置
    
    # mininet-wifi 文档网站 包含mininet-wifi和containernet安装指引
    # ps. 文档提供一个参考 最好根据github中readme的指示进行环境配置指引
    https://mininet-wifi.github.io/get-started/ 

    # github仓库地址
    https://github.com/intrig-unicamp/mininet-wifi # mininet-wifi github
    https://github.com/ramonfontes/containernet # containernet github
###### ps. containernet的安装会让mn-wifi失去一部分功能 例如 mn --wifi会失效 
###### pss. 通过重新install mininet-wifi 可以解决上面那个问题
###### psss. 或许正确的安装步骤是 先安装containernet 在是mininet-wifi 我就不去验证了

## ryu 安装配置 abandon
    pip install setuptools==59.5.0 # 将setuptools版本降低 过高的版本会导致ryu下载失败 毕竟ryu缺少维护
    
    pip install ryu # 下载安装ryu依赖
    
    # ryu下载会自动连同依赖一并 但是eventlet在0.30.2有一些API的修改 会导致ryu
    # 因此 需要将版本降低 毕竟ryu缺少维护
    pip install eventlet==0.30.1 
    
    # 检测是否安装成功
    ryu --v # 是否有版本号

    ryu-manager # 是否报错 

    # 如果ryu-manager运行成功 应当出现如下字段:
        loading app ryu.controller.ofp_handler
        instantiating app ryu.controller.ofp_handler of OFPHandler
    
## 启动环境

## 报错 abandon
    docker.errors.APIError: 这说明已经有重复名称的docker容器存在 无论启动与否
        解决: 1、sudo docker ps -a                                 # 查看所有docker容器
             2、sudo docker stop 容器名称1[ 容器名称2 | ...]        # 运行中的容器是无法被删除 因此先停止容器
             3、sudo docker rm 容器名称1[ 容器名称2 | ...]         # 删除容器 ps. 名称一般是 mn.xxx


# mininet-wifi 电子书 abandon
    https://github.com/ramonfontes/mn-wifi-ebook


# mininet指令 abandon
    # 获取信道增益
    # 不要与wmediumd一同使用
    py sta1.wintfs[0].
    
    # 设置信道增益
    net.addStation(... antennaGain=10)              # 代码
    py ap1.setAntennaGain(10, intf='ap1-wlan1')     # 指令

    # CLI中设置信号强度
    py sta1.setTxPower(10)
    py ap1.setTxPower(1)

# iw指令 abandon

    显示站点sta1中sta1-wlan0的连接信息
        sta1 iw dev sta1-wlan0 info

        sta1 iw dev sta1-wlan0 link  

        sta1 iw dev sta1-wlan0 scan # 可以获得信号强度signal
            ps. 设备存在一个接收灵敏度 ,下面内容的描述可以看出 越接近0越好 最好不要让信号低于接收灵敏度
            pss. 此外如果AP功率超过station 可能导致Station能收到AP的消息 AP收不到Station的消息
                
                    普通802.11g产品的接收灵敏度一般为-85dBm，
                    目前市面上的无线产品接收灵敏度最高可达-105dBm，
                    比普通产品提高了20dBm。而专业接收机的接收灵敏度可以达到-120dBm。
    
    限制无线传输比特率 ps.没整明白 不像360/火绒的网络工具那样能限制到具体的多少kb多少mb
        # 5GHz和2.4GHz？

        sta1 iw dev sta1-wlan0 set bitrates legacy-5 9
        sta1 iw dev sta1-wlan0 set bitrates legacy-5 6
         
        sta1 iw dev sta1-wlan0 set bitrates legacy-2.4 3
    
    
    设置发射功率
    (别用！ 没用 用【py setTxPower(xx)】)
    ps. 命令对station或者ap都是有效的 但是mn不知道 所以带宽之类的没有随着power改变
        # 设置sta1-wlan0接口的发射功率为10 dBm
        iw dev sta1-wlan0 set txpower fixed 1000



# wireshark工具
    一个用于捕获网络中数据包的工具 可以帮助开发者直观地看到mininet-wifi中数据的流动情况
    启动命令：
        sudo wireshark

# miniedit abandon
    Q. 如何保存设计好的网络为python脚本
    A. 左上角 File - Export Level 2 Script - save


# 其他
    网络管理器       状态查询/关闭/启动
    sudo systemctl status/stop/run NetworkManager.service

# 注意 abandon
    mininet-wifi的环境由sigal_ap_xx_staion.py定义，主要用于提供任务卸载过程中的网络仿真
    而其他部分例如计算速率、队列情况的环境由./env下实现，两个部分的代码相互独立 如果要更改环境需要一起修改


    mininet-wifi 环境中存在3中类型的节点 
        无线接入点AP
        无线移动站点station
        有限接入点host
        
        其中ap接入点采用的是OSVAP 地址为127.0.0.1 意味着与所有其他节点的通信操作 例如ping操作 都是直接通过本地回环进行的
        因此，为了更好的模拟网络环境，采用station经由AP与host的方式模拟通信过程

        但是，为了方便状态采集 特别是信号相关，agent代码可以视为AP在运行 agent无法通过ifconfig指令获得host的ip,host的ip是通过代码写死的
        station和host在mininet-wifi中用于无线环境仿真 
        因此 在网络部分 ES服务器可以视为在host中运行 在其他仿真的数学计算以及其他代码的运行可以被视作在AP中
        
        
# NS3 
    运行 mythird.cc文件 并启用tracing:
        /ns3 run 'scratch/mythird --tracing=1'

