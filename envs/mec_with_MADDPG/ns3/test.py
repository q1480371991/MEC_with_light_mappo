try:
    from ns import ns
except ModuleNotFoundError:
    raise SystemExit(
        "Error: ns3 Python module not found;"
        " Python bindings may not be enabled"
        " or your PYTHONPATH might not be properly configured"
    )

def main():
    # 创建仿真器实例
    sim = ns.core.Simulator()

    # 创建AP节点和Station节点
    ap_node = ns.network.Node()
    station_node = ns.network.Node()

    # 安装Wifi设备
    wifi_phy = ns.wifi.YansWifiPhyHelper.Default()
    wifi_channel = ns.wifi.YansWifiChannelHelper.Default()
    wifi_mac = ns.wifi.NqapWifiMacHelper.Default()
    wifi_channel.SetPropagationDelayModel(ns.core.ConstantPropagationDelayModel())
    wifi_helper = ns.wifi.WifiHelper()
    wifi_helper.SetStandard(ns.wifi.WIFI_PHY_STANDARD_80211g)
    wifi_helper.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                        "DataMode", ns.core.StringValue("OfdmRate54Mbps"))

    wifi_devices = wifi_helper.Install(wifi_phy, wifi_channel, wifi_mac, ap_node, station_node)

    # 配置IP地址
    ipv4_helper = ns.internet.Ipv4AddressHelper()
    ipv4_helper.SetBase(ns.network.Ipv4Address("192.168.1.0"), ns.network.Ipv4Mask("255.255.255.0"))
    ap_if = ipv4_helper.Assign(wifi_devices)

    # 安装UDP回显服务器应用于AP节点
    echo_server = ns.UdpEchoServerHelper(9)
    server_apps = echo_server.Install(ap_node)
    server_apps.Start(ns.Seconds(0.0))
    server_apps.Stop(ns.core.Seconds(10.0))

    # 定义发送数据的函数
    def send_data(node, size, start_time):
        client = ns.applications.UdpEchoClientHelper(ap_if.GetAddress(0), 9)
        client.SetAttribute("MaxPackets", ns.core.UintegerValue(1))
        client.SetAttribute("Interval", ns.core.TimeValue(ns.core.Seconds(1.0)))
        client.SetAttribute("PacketSize", ns.core.UintegerValue(size * 1024 * 1024 * 8))  # 转换为bit

        client_apps = client.Install(node)
        client_apps.Start(ns.core.Seconds(start_time))
        client_apps.Stop(ns.core.Seconds(start_time + 1.0))

    # 在第2秒，第6秒和第7秒发送不同大小的数据包
    send_data(station_node, 3, 2.0)
    send_data(station_node, 2.25, 6.0)
    send_data(station_node, 1, 7.0)

    # 运行仿真器
    sim.Stop(ns.core.Seconds(10.0))
    sim.Run()
    sim.Destroy()

if __name__ == "__main__":
    main()
