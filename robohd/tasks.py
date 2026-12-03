"""RoboCasa365 task sets of RoboHD's 42 tasks: nine are target-split tasks, the rest pretrain-split composite tasks."""

TARGET = {
    'DeliverStraw': 'composite_seen', 'GetToastedBread': 'composite_seen', 'PackIdenticalLunches': 'composite_seen',
    'SetUpCuttingStation': 'composite_seen', 'SteamInMicrowave': 'composite_seen', 'StoreLeftoversInBowl': 'composite_seen',
    'ArrangeBreadBasket': 'composite_unseen', 'GatherTableware': 'composite_unseen', 'MakeIceLemonade': 'composite_unseen',
}


def task_set(task):
    return TARGET.get(task, 'pretrain_composite')
