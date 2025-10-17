import math
from collections import deque

from envs.mec_with_MADDPG.const import IP_ADDR
from envs.mec_with_MADDPG.env.task import Task


# 为了方便 节点的idx从1开始
class Node:
    def __init__(self, idx):
        self.idx = idx

        # 处理队列 p_queue  双端队列
        self.p_queue: deque[Task] = deque()

        # 记录所有生成的任务
        self.history_task: list[Task] = []

        # self.mn_mapping = None

    def add_p_queue(self, task):
        self.p_queue.appendleft(task)

    def pop_queue(self):
        task = self.p_queue.pop()
        return task

    def log_task(self, task):
        self.history_task.append(task)

    def get_history_cmp_tasks(self):
        tasks = []
        for t in self.history_task:
            if t.status == 0:
                tasks.append(t)

        return tasks

    def get_history_drop_tasks(self):
        tasks = []
        for t in self.history_task:
            if t.status == 1:
                tasks.append(t)

        return tasks

    # 这个时刻的负载
    def load_status(self, time_step):
        # 负载情况 暂定为总的cpu密度
        task_list = []
        load_status = 0

        # 取出所有元素
        while self.p_queue:
            task_list.append(self.p_queue.popleft())

        for task in task_list:
            # 当前时刻的负载
            # 因为队列是包含了还未传输到达的任务的
            if task.entry_queue_time <= time_step:
                load_status += task.size * task.dense
        # 将所有元素按原顺序放回队列
        while task_list:
            self.p_queue.appendleft(task_list.pop())

        return load_status

    def get_now_task(self) -> Task:
        # 取出
        l_task = self.p_queue.pop()
        # 放回
        self.p_queue.append(l_task)

        return l_task

    def get_queue_head(self) -> Task:
        # 取出
        task = self.p_queue.popleft()
        # 放回
        self.p_queue.appendleft(task)

        return task

    # 根据当前时间和任务生成时间的差值抛弃超时任务
    def abandon_overtime_task_in_queue(self, time_step):
        task_list = []
        # 取出所有元素
        while self.p_queue:
            task_list.append(self.p_queue.popleft())

        # 更新状态并过滤超时任务
        filtered_task_list = []
        for task in task_list:
            if time_step > task.general_time_step and time_step - task.general_time_step:
                task.status = 1
            if task.status != 1:
                filtered_task_list.append(task)

        # 将所有元素按原顺序放回队列
        while filtered_task_list:
            self.p_queue.appendleft(filtered_task_list.pop())

    # 根据任务预期完成时间抛弃超时任务
    def update_queue_via_time_step(self, time_step):
        '''
        当前队列是否有任务 如果有
        更新当前处理队列 是否完成 完成则更新队列状态
        :param time_step: 当前时间帧 第几秒
        :return: 当前任务是否完成了

        '''
        if not self.p_queue:
            return
        n_task = self.get_now_task()
        # 当前任务是否完成或丢弃
        if n_task.is_drop():
            return False

        if n_task.is_finished(time_step):
            # 从队列中删除
            finished_task = self.pop_queue()

            # 任务在队列中的时间分为两种情况 1.本地计算 2.ES计算
            # 本地计算下    queue_delay = 处理时间+等待时间 =
            # ES计算下     queue_delay = 处理时间 + 等待时间 = 任务生成到结束时间 - 传输时间
            queue_delay = finished_task.total_delay
            if finished_task.trans_delay:
                queue_delay = finished_task.total_delay - finished_task.trans_delay

            # 检查队列 一直到下一个可以被完成的任务
            # 根据上一个完成的total时间 计算等待时间
            # 对抛弃的任务更改状态
            while self.p_queue:
                task = self.get_now_task()
                task.complete_time_cost(queue_delay, finished_task.entry_queue_time)

                # print(f'next task : {task.idx}, task_size : {task.size} ,task_total_delay : {task.total_delay},'
                #       f'task_compute_delay: {task.compute_delay}, '
                #       f'task_queue_delay: {task.queue_wait}')

                # 下一个任务是否能被完成
                if task.is_drop():
                    # 抛弃无法完成的任务
                    self.pop_queue()
                    task.status = 1
                    continue
                # 找到预期能能完成的为止
                break

            return True
        return False


class WD(Node):
    def __init__(self, idx, es_idx, dst=100):
        super().__init__(idx)
        self.es_idx = es_idx
        self.ip_addr = f'{IP_ADDR}{idx}'
        self.arrive_task_cache: Task = None
        self.dst: int = dst
        self.power_percentage = 0  # 0 ~ 1
        self.strategy = None

    def set_arrive_task(self, task):
        # 记录历史生成的task
        self.history_task.append(task)
        self.arrive_task_cache = task

    def clean_cache(self):
        self.arrive_task_cache = None


class ES(Node):
    def __init__(self, idx):
        super().__init__(idx)
        self.ip_addr = IP_ADDR + '21'
        self.wlan = f'ap{idx}-wlan1'

    def sort_queue(self):

        # 队列为空 不进行sort
        if len(self.p_queue) == 0:
            return

        # 将队列转换为列表并排序
        sorted_list = sorted(list(self.p_queue), key=lambda task: task.entry_queue_time, reverse=True)
        # 清空队列并将排序后的任务添加回队列
        self.p_queue.clear()
        self.p_queue.extend(sorted_list)

        if self.p_queue[-1].total_delay is None:
            self.p_queue[-1].complete_time_cost()
