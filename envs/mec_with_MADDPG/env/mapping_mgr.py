from env.object import ES, WD


class MappingMgr:
    def __init__(self):
        self.host_wd_mapping: dict[ES: list[WD]] = {}

    # 如果es有对应的list 返回list 否则返回 空list
    def get_wd_by_host(self, es: ES):
        if es in self.host_wd_mapping:
            return self.host_wd_mapping.get(es)

        return []

    # 将es和wd的对应关系存放在一起
    def add_mapping(self, es: ES, wd: WD):
        if es not in self.host_wd_mapping:
            self.host_wd_mapping[es] = []

        self.host_wd_mapping[es].append(wd)
