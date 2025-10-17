class PreCache:
    def __init__(self, states, actions, tasks, next_states):
        '''
        :param states: 1 x ES_NUM
        :param actions: 1 x ES_NUM
        :param tasks:  ES_NUM x DEVICE_PER_ES_NUM
        :param next_states: 1 x ES_NUM
        '''
        self.states = states
        self.actions = actions
        self.tasks = tasks
        self.next_states = next_states