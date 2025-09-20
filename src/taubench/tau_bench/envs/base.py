# Copyright Sierra

import random
from hashlib import sha256
from src.taubench.tau_bench.envs.tool import Tool
from typing import Any, Callable, Dict, List, Type, Optional, Set, Union, Tuple
from utils.utils import getInfo
from src.taubench.tau_bench.envs.user import load_user, UserStrategy
from src.taubench.tau_bench.types import (
    Action,
    Task,
    EnvInfo,
    EnvResetResponse,
    EnvResponse,
    RewardResult,
    RewardOutputInfo,
    RewardActionInfo,
    RESPOND_ACTION_NAME,
)


ToHashable = Union[
    str, int, float, Dict[str, "ToHashable"], List["ToHashable"], Set["ToHashable"]
]
Hashable = Union[str, int, float, Tuple["Hashable"], Tuple[Tuple[str, "Hashable"]]]



def to_hashable(item: ToHashable) -> Hashable:
    if isinstance(item, dict):
        return tuple((key, to_hashable(value)) for key, value in sorted(item.items()))
    elif isinstance(item, list):
        return tuple(to_hashable(element) for element in item)
    elif isinstance(item, set):
        return tuple(sorted(to_hashable(element) for element in item))
    else:
        return item


def consistent_hash(
    value: Hashable,
) -> str:
    return sha256(str(value).encode("utf-8")).hexdigest()



class Env(object):
    def __init__(
        self,
        data_load_func: Callable[[], Dict[str, Any]],
        tools: List[Type[Tool]],
        tasks: List[Task],
        wiki: str,
        rules: List[str],
        user_strategy: Union[str, UserStrategy],
        user_model: str,
        user_provider: Optional[str] = None,
        task_index: Optional[int] = None,
        model_for_api_agent: str ='o3-mini',
        model_of_gen_doc: str = "gpt-4o-mini",
        max_tokens_of_gen_doc:int = 4096,
        numberOfDems: int = 1,
        seed_of_gen_doc: int = 1,
        use_gt_doc: bool = False,
        raw_dems: bool = False,
        include_examples_in_gt_doc: bool = False,
        includeParamsExplicitly_gen_doc: bool = True,
        redo_gen: bool = False,
        use_val: bool = False,
        initial_generate_with_online: bool = False,
        update: bool = False,
        use_online_raw_dems: bool = False,
        online_dems_from_raw_dems: bool = False,
        qid: int = 0,
        attach_dems_to_gen_doc: bool = False,
        attach_lessons: bool = False,
        traindems = None,
        **kwargs
      
    ) -> None:
        super().__init__()
        self.data_load_func = data_load_func
        self.data = data_load_func()
        self.tools_available = kwargs.get('tools_available', [])
        self.tools_available_info = kwargs.get('tools_available_info', [])
    
        if self.tools_available == []:
            for tool in tools:
                
                info = getInfo(tool=tool, 
                            model_of_gen_doc= model_of_gen_doc,
                            max_tokens_of_gen_doc = max_tokens_of_gen_doc,
                            numberOfDems = numberOfDems,
                            seed_of_gen_doc = seed_of_gen_doc,
                            use_gt_doc = use_gt_doc,
                            raw_dems = raw_dems,
                            include_examples_in_gt_doc = include_examples_in_gt_doc,
                            includeParamsExplicitly_gen_doc = includeParamsExplicitly_gen_doc,
                            redo_gen = redo_gen,
                            initial_generate_with_online = initial_generate_with_online,
                            update = update,
                            use_online_raw_dems = use_online_raw_dems,
                            online_dems_from_raw_dems = online_dems_from_raw_dems,
                            attach_dems = attach_dems_to_gen_doc,
                            attach_lessons = attach_lessons,
                            traindems=traindems,
                            model_for_api_agent=model_for_api_agent
                        )
                #print('info from getInfo', info)
                if info is not None:
                    tool.get_info()["function"]["description"] = info
                    #print('tool info', tool.get_info()["function"]["description"])
                    self.tools_available.append(tool)
                    self.tools_available_info.append(info)
        #print('tools available', self.tools_available)
        self.tools_map: Dict[str, Type[Tool]] = {
            tool.get_info()["function"]["name"]: tool for tool in self.tools_available
        }


        self.tools_info = self.tools_available_info

        print(self.tools_info)
        self.terminate_tools = []
        self.tasks = tasks
        if task_index is not None:
            self.task_index = task_index
        else:
            self.task_index = random.randint(0, len(tasks))
        print(self.task_index, 'len tasks', len(self.tasks))
        self.task = tasks[self.task_index]
        self.wiki = wiki
        self.rules = rules
        self.user = load_user(
            user_strategy=user_strategy, model=user_model, provider=user_provider
        )
        self.actions: List[Action] = []

    def reset(self, task_index: Optional[int] = None) -> EnvResetResponse:
        if task_index is None:
            #task_index = random.randint(0, len(self.tasks))
            availabe_task_indices = [
                i for i in range(len(self.tasks))
                if self.has_all_required_toools(self.tasks[i])
            ]
            if not availabe_task_indices:
                raise ValueError("No tasks found with all required tools available")
            task_index = random.choice(availabe_task_indices)
        elif not self.has_all_required_tools(self.tasks[task_index]):
            raise ValueError(f"Skipping {task_index} because all required tools not available")
        
        self.task_index = task_index
        self.data = self.data_load_func()
        self.task = self.tasks[task_index]
        self.actions = []
        initial_observation = self.user.reset(instruction=self.task.instruction)
        return EnvResetResponse(
            observation=initial_observation, info=EnvInfo(task=self.task, source="user")
        )
    
    def has_all_required_tools(self, task: Task) -> bool:
        required_tools = [action.name for action in task.actions]
        print(required_tools)
        return all(tool in self.tools_map for tool in required_tools)
    
    def step(self, action: Action) -> EnvResponse:
        self.actions.append(action)

        info = EnvInfo(task=self.task)
        reward = 0
        done = False
        if action.name == RESPOND_ACTION_NAME:
            observation = self.user.step(action.kwargs["content"])
            info.source = "user"
            done = "###STOP###" in observation
        elif action.name in self.tools_map:
            try:
                observation = self.tools_map[action.name].invoke(
                    data=self.data, **action.kwargs
                )
            except Exception as e:
                observation = f"Error: {e}"
            info.source = action.name
            if action.name in self.terminate_tools:
                done = True
        else:
            observation = f"Unknown action {action.name}"
            info.source = action.name

        if done:
            reward_res = self.calculate_reward()
            reward = reward_res.reward
            info.reward_info = reward_res
            info.user_cost = self.user.get_total_cost()
        return EnvResponse(observation=observation, reward=reward, done=done, info=info)

    def get_data_hash(self) -> str:
        return consistent_hash(to_hashable(self.data))

    def calculate_reward(self) -> RewardResult:
        data_hash = self.get_data_hash()
        reward = 1.0
        actions = [
            action for action in self.task.actions if action.name != RESPOND_ACTION_NAME
        ]

        # Check if the database changes are correct. If they are not correct, then we set the reward to 0.
        # TODO: cache gt_data_hash in tasks.py (low priority)
        self.data = self.data_load_func()
        for action in self.task.actions:
            if action.name not in self.terminate_tools:
                self.step(action)
        gt_data_hash = self.get_data_hash()
        info = RewardActionInfo(
            r_actions=data_hash == gt_data_hash, gt_data_hash=gt_data_hash
        )
        if not info.r_actions:
            reward = 0.0

        if len(self.task.outputs) > 0:
            # check outputs
            r_outputs = 1.0
            outputs = {}
            for output in self.task.outputs:
                found = False
                for action in self.actions:
                    if (
                        action.name == RESPOND_ACTION_NAME
                        and output.lower()
                        in action.kwargs["content"].lower().replace(",", "")
                    ):
                        found = True
                        break
                outputs[output] = found
                if not found:
                    r_outputs = 0.0
                    reward = 0.0
            info = RewardOutputInfo(r_outputs=r_outputs, outputs=outputs)
            
        return RewardResult(reward=reward, info=info, actions=actions)
