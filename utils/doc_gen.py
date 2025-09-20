import openai
import numpy as np
from sentence_transformers import SentenceTransformer, util
import argparse
from dotenv import load_dotenv
import json
import os
import random
from tiktoken import encoding_for_model
import pickle
import traceback
from transformers import BertTokenizer, BertModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
import sys
import re
project_root = os.path.abspath(os.path.curdir)
sys.path.append(project_root)
from utils.openai_utils import get_gpt_response
import random
from collections import defaultdict
import pandas as pd
import ast
import traceback
import ast
import inspect
import textwrap
import threading

file_lock = threading.Lock()

def get_function_body(fn):
    source = inspect.getsource(fn)
    source = textwrap.dedent(source)
    
    # Parse source into AST
    tree = ast.parse(source)
    func_node = tree.body[0]

    # Remove the docstring node if present
    if (
        isinstance(func_node, ast.FunctionDef)
        and isinstance(func_node.body[0], ast.Expr)
        and isinstance(func_node.body[0].value, ast.Constant)
        and isinstance(func_node.body[0].value.value, str)
    ):
        func_node.body.pop(0)

    # Unparse AST back to code (Python 3.9+)
    body_only = "\n".join(ast.unparse(stmt) for stmt in func_node.body)

    return body_only

def get_function(dataset : str, tool_name : str):

    if dataset == 'workbench':
        from scripts.agent_system.src.WB.src.tools import toolkits

        for tool in toolkits.all_tools:
            if tool.name == tool_name:
                return tool.func
    if dataset == 'taubench':
        from data.taubench_tools import TAUBENCH_NAME_TO_IMPS
        return TAUBENCH_NAME_TO_IMPS[tool_name]

    return None 

def parse_function_doc(doc_text):
    lines = doc_text.strip().splitlines()

    name = ""
    description_lines = []
    return_lines = []
    parameters = {}
    required = []

    section = None

    param_regex = re.compile(
        r'^-?"?(\w+)"?:\s*(Required|Optional)\.?\s*(String|Integer|Boolean|Array|List|Array of Strings)\.?\s*(.+)',
        re.IGNORECASE
    )

    for line in lines:
        line = line.strip()
        if line.startswith("Name:"):
            name = line[len("Name:"):].strip()
        elif line.startswith("Description:"):
            section = "description"
        elif line.startswith("Input Parameters:"):
            section = "params"
        elif line.startswith("Return:"):
            section = "return"
        elif section == "description":
            description_lines.append(line)
        elif section == "return":
            return_lines.append(line)
        elif section == "params":
            if "no input parameters" in line.lower():
                parameters = {}
                required = []
                break
            match = param_regex.match(line)
            if match:
                param_name, req, param_type, param_desc = match.groups()
                json_type = "string"
                if "integer" in param_type.lower():
                    json_type = "integer"
                elif "boolean" in param_type.lower():
                    json_type = "boolean"
                elif "array" in param_type.lower() or "list" in param_type.lower():
                    json_type = "array"
                parameters[param_name] = {
                    "type": json_type,
                    "description": param_desc.strip()
                }
                if json_type == "array":
                    parameters[param_name]["items"] = {"type": "string"}
                if req.lower() == "required":
                    required.append(param_name)

    # Clean and combine description and return
    description_text = re.sub(r"`(.+?)`", r"\1", " ".join(description_lines)).strip()
    return_text = " ".join(return_lines).strip()
    if return_text:
        description_text = description_text.rstrip('.') + ". " + return_text

    return {'type' : 'function',
            "function": {
        "name": name,
        "description": description_text,
        "parameters": {
            "type": "object",
            "properties": parameters,
            "required": required if required else []
        }
    }
    }

print(project_root)
#adapted from ToolAlpaca
guidelines = '''Guidelines:
1. For the API function, detail its purpose, input requirements, and output results.
2. For function input, present it in JSON format. Each key should be the input parameter's name, and its value should be a string
indicating whether it's required or not, its type, and a brief description, such as "Required/Optional. Integer. {some description}".
3. The input parameters you include in your documentation should be restricted to values you have seen in the example demonstrations,
DO NOT MAKE UP NEW INPUT PARAMETERS!!!!!!!!

Specifically, consider adding/editing if you can: 
- valid input values for the input parameters. Consider if the variable is categorical and takes only a finite set of values.
- for each input parameter, whether or not it is required and the value type.  
- if the input parameter is a string representing the date, be careful with the formatting 
- the return value type and/or what it represents. For example, if the output is has '.png' or '.pdf', that means it returns a filepath
- the natural language description of the functions, input parameters, and return values

4. Output with the following format:

Name: function name
Description: 
short description of function

Input Parameters: 
List of all input variables formatted with name: description
Each input variable should be on a separate line.


Return: 
function output, describe all the output variable that this function will return
'''

DOC_GEN_SYS_PROMPT = f'''
You are given the demonstrations of an API function. Your task is to create a comprehensive introduction for this API function.
The demonstration will include:
1) the name 
2) input parameter names
3) an example task it is trying to solve. Note that some demonstrations of an API are part of sequence of function calls. You will not be given the whole sequence, just the call of the function in question.
Some demonstrations may include the output of the function call.
{guidelines}
'''

UPDATE_DOC_GEN_SYS_PROMPT = f'''
You are given an AI-generated documentation of an API function, and you are given the demonstrations of that API function. 
Your task is to update the AI-generated documentation. 
1) the name 
2) input parameter names
3) an example task it is trying to solve. Note that some demonstrations of an API are part of
sequence of function calls. You will not be given the whole sequence, just the call of the function in question.

From the given demonstrations, please update the documentation with more details.

Please follow the guidelines as in the initial generation, listed below:
{guidelines}
'''


DOC_PARAPHRASE_SYS_PROMPT = '''
You will be given documentation of an API function. 
For the natural language descriptions of the function, input parameters, and return value, please paraphrase them.
The paraphrased version should have the same semantic meaning as the original 
so someone can have the same understanding of the function as if they read the original.
DO NOT ADD INFORMATION THAT'S NOT IN THE ORIGINAL DOCUMENT!
ABSOLUTELY DO NOT CHANGE THE NAME OF FUNCTION OR THE NAME OF THE INPUT OR OUTPUT VALUES. FURTHERMORE DO NOT CHANGE THE VALUE 
TYPE OF THE INPUT AND OUTPUTS.
'''

def getDemonstrations(dataset, keys = [#"Name of Function", 
                                       "Overall Task/Query",
                                       "User Instruction",
                                         #"Number of Steps to Complete Task/Query", 
                                         #"Step", 
                                         #"Number of Steps of this Demonstration Trajectory", 
                                        #  "Demonstration of Function for Task/QUery", 
                                        "Conversation History/Previous Steps",
                                        "Demonstration of Function", 
                                         "Thought of Agent For This Step", 
                                         #"Demonstration of Task/Query", 
                                         "Output",
                                         "Return"]):

    filename =  f'processed_demonstrations/{dataset}.json'

    with open(filename, 'r') as f:
        data = json.load(f)
    
    #keys = [key for key in keys if key in list(data.items())[0][1]]
    #print(data)
    for api in data:
        data[api] = [{key: dem[key] for key in keys if key in dem} for dem in data[api]]
    print(data)
    return data

def getListofUsedParemeters(info, mode = 'dems'):
    #print(dems)
    if mode == 'dems':
        dems = info
        pattern = r'(\w+)\s*='
        l = []
        for d in dems:

            #print(d)
            l.extend(re.findall(pattern, 
                                d['Demonstration of Function']
                                #d['Demonstration of Task/Query']
                                )
                     )
        l = list(set(l))
        return l
        #return list(set([re.findall(pattern, d['Demonstration of Task/Query']) for d in dems]))
    else:
        doc = info
        input_params = re.findall(r'(?<=Input Parameters:)(.*?)(?=\n[A-Za-z])', doc, re.DOTALL)

        param_names = re.findall(r'(\w+):', input_params[0])
        return list(set(param_names))  


def getNumInputTokens(model, dems):
    
    #enc = encoding_for_model(model)
    return 0 #len(enc.encode(str(dems)))




def train_test_split_by_api(dataset = 'workbench', test_size = 0.2, random_state = 0):
    
    folder = os.path.join(os.getenv("MAIN_FOLDER"), 'train_test_splits')
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, f'{dataset}_{test_size}_{random_state}.json')
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            data = json.load(f)
        train_dict = data['train']
        test_dict = data['test']

    else:
        if dataset == 'taubench':
            task_key = 'User Instruction'
        else:
            task_key = 'Overall Task/Query'
        data_dict = getDemonstrations(dataset=dataset)
        #print(data_dict)
        
        random.seed(random_state)

        train_dict = defaultdict(list)

        test_dict = defaultdict(list)

        all_train_queries, all_test_queries = [], []
        
        for api, api_dems in data_dict.items():
            #print(api)
            remaining_queries = set()
            for dem in api_dems:
                q = dem[task_key]
                if q in all_train_queries:
                    train_dict[api].append(dem)
                elif q in all_test_queries:
                    test_dict[api].append(dem)
                else:
                    remaining_queries.add(q)


            num_test_queries = int(len(remaining_queries) * test_size)
            #print(api, 'remaining queries',  'num test queries', num_test_queries)
            random.seed(random_state)
            test_queries = set(random.sample(list(remaining_queries), num_test_queries))
            
            train_queries = set(remaining_queries) - test_queries

            all_train_queries.extend(train_queries)
            all_test_queries.extend(test_queries)

            for dem in api_dems:
                q = dem[task_key]
                if q in all_train_queries:
                    train_dict[api].append(dem)
                else:
                    test_dict[api].append(dem)

        data = {'train': train_dict, 'test': test_dict}

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        
        if dataset in ['taubench']:

            with open(os.path.join(os.getenv('MAIN_FOLDER'), 'data', 'TauBench', 'task2id.json'), 'r') as f:
                task2id = json.load(f)
            train_ids = [task2id.get(q, -1) for q in all_train_queries]
            test_ids = [task2id.get(q, -1) for q in all_test_queries]
            task_ids = {'train': train_ids, 'test': test_ids}

            with open(os.path.join(folder, f'{dataset}_{test_size}_{random_state}_ids.json'), 'w') as f:
                json.dump(task_ids, f)
                
        # if dataset in ['crmarena']:

        #     with open(os.path.join(os.getenv('MAIN_FOLDER'), 'data', 'TauBench' if dataset == 'taubench' else 'CRMArena-main', 'task2id.json'), 'r') as f:
        #         task2id = json.load(f)
        #     # train_ids = [task2id.get(q, -1) for q in all_train_queries]
        #     # test_ids = [task2id.get(q, -1) for q in all_test_queries]
        #     task_ids = {'train': all_train_queries, 'test': test_ids}

        #     with open(os.path.join(folder, f'{dataset}_{test_size}_{random_state}.json'), 'w') as f:
        #         json.dump(task_ids, f)

        print(len(train_dict.keys()), len(test_dict.keys()), len(set(all_train_queries)), len(set(all_test_queries)))
    return dict(train_dict), dict(test_dict)

ONLINE_EVAL_SYS_PROMPT = '''
You are evaluating the API calls of a tool-based agent. You will be given a query with a accompany trajectory
of API calls that try to solve the task. You will be told if the trajectory is correct or not. Each API call presented
in the trajectory will be formatted as a json dictionary. We will specify an API call in the trajectory for you to evaluate and explain whether the API call was used correctly. Your response will be used
as verbal feedback to the tool-based agent. 
Please consider elements like:
1) whether or not this was a repeated call
2) the parameters are filled correctly
3) whether or not the API is used in the correct order of the sequence
'''

ONLINE_EVAL_USER_PROMPT = '''
Here is the task:
{task}

Here is the API-call trajectory by the agent trying to fulfill this trajectory:
{traj} 

Whether or not the API-call trajectory is correct: {correct} 

Please evaluate the demonstration of this api function.

{dem}

Please consider elements like:
1) whether or not this was a repeated call
2) the parameters are filled correctly
3) whether or not the API is used in the correct order of the sequence
'''

keys_for_online_eval = [
                        "Name of Function", 
                        #"Overall Task/Query", 
                        #"Number of Steps to Complete Task/Query",               
                       # "Number of Steps of this Demonstration Trajectory",
                       # "Step",
                         
                        "Conversation History/Previous Steps",
                        "Thought of Agent For This Step",
                        # "Demonstration of Task/Query", 
                        "Demonstration of Function", 
                        #"Evaluation of Demonstration",
                        "Return"
                        ]



def getOnlineDems(dataset = 'workbench', domain = 'analytics', tool_selection = 'all',  **kwargs):
    #dataset = kwargs.get('dataset', 'workbench')
    model_of_gen_doc = kwargs.get('model', 'o3-mini')
    numberOfDems = kwargs['numberOfDems']
    seed = kwargs['seed']
    model_api_agent = kwargs.get('model_api_agent', 'o3-mini')
    online_dems_from_raw_dems = kwargs.get('from_raw_dems', False)
    print('value of online dems from raw dems' ,online_dems_from_raw_dems)
    eval_model_for_dems = kwargs.get('eval_model_for_dems', model_of_gen_doc)
    use_eval = kwargs.get('use_eval', True)

    os.makedirs('processed_online_dems', exist_ok=True)
    save_file= os.path.join('processed_online_dems',f'{dataset}_{seed}_{numberOfDems}_offline_dems_model_api_agent_{model_api_agent}_{"online_from_raw_dems_" if online_dems_from_raw_dems else ""}{eval_model_for_dems if use_eval else ""}.json')
    print('getting online dems from', save_file)
    dems = defaultdict(list)
    if os.path.exists(save_file):
        with file_lock:
            with open(save_file, 'r') as f:
                dems = json.load(f)
    
    else:
        results_file = os.path.join(os.getenv('SIMULATION_BASE_DIR'), dataset, f'{model_api_agent}_for_api_agent/{numberOfDems}_dems/') # '/Users/bhrijpatel/Documents/GitHub/api_demonstrations/results/simulation/'
        if not online_dems_from_raw_dems:
            results_file += f'{model_of_gen_doc}_{seed}/'
        else:
            results_file += f'raw_dems_{seed}/' 
        if dataset == 'workbench':

            results_file += f'{seed}_trainq.csv'
            print('reading training results from', results_file)
            #results_file += f'{domain}_results{f"_{domain}_tools_only" if tool_selection == 'domain' else ""}_trainq.csv'
            df = pd.read_csv(results_file)
            
            
            for index in range(len(df)):
                if pd.isna(df['error'][index]) or "skipping query" not in df['error'][index]:
                    try:
                        print('reformatting traj')
                        traj = ast.literal_eval(df['demonstrations'][index])
                        task = df['query'][index]
                        correct =  df['correct'][index]
                        no_actions = df['no_actions'][index]

                        dem_history = []
                        for d_index, dem in enumerate(traj):
                            print(dem, type(dem))
                            
                            pattern = r"array\((\[[^\]]*\]),\s*dtype=object\)"
                            cleaned = re.sub(pattern, r"\1", dem)
                            dem = ast.literal_eval(cleaned)
                            print(dem["Overall Task/Query"])
                            for old_key, new_key in zip(['Output', 'Demonstration of Task/Query'], ['Return', 'Demonstration of Function']):

                                if old_key in dem:
                                    dem[new_key] = dem[old_key]
                                    del dem[old_key]

                         
                            dem['Conversation History/Previous Steps'] = [d['Demonstration of Function'] for d in dem_history]
                            
                            # dem_history.append({str(key) : str(dem[key]) for key in keys_for_online_eval})
                            dem_history.append(dem)
                        traj_just_calls = [d['Demonstration of Function'] for d in dem_history]
                        for dem in dem_history:
                            if 'Evaluation of Demonstration' not in dem and use_eval:
                        
                                dem_to_eval = {str(key) : str(dem[key]) for key in keys_for_online_eval}
                                
                                
                                #print(traj_just_calls)
                                messages=[
                                    {"role": "system", "content": ONLINE_EVAL_SYS_PROMPT},
                                    #{"role": "system", "content": 'hello'},
                                    {"role": "user", "content": ONLINE_EVAL_USER_PROMPT.format(task = task, traj = traj_just_calls, correct = correct, dem=dem_to_eval)},
                                ] 

                                try:
                                    eval = get_gpt_response(messages=messages, model=eval_model_for_dems, max_tokens=4096, seed = seed)
                                    dem['Evaluation of Demonstration'] = eval 
                                    #dem['Overall Task/Query'] = task
                                except Exception as e:
                                    print(e)
                                    
                            dems[dem['Name of Function']].append(dem)             
                        print('success')
                        print(list(dems.keys()))
                        with open(save_file, 'w') as f:
                            json.dump(dems, f)  

                    except Exception as e:
                        print('passing', e)
                        traceback.print_exc()
        elif dataset in ['apigen']:

            results_file = os.path.join(results_file, 'apigen_api20_trainq.json')
            with open(results_file) as f:
                data = json.load(f)
                    
            eval_file = os.path.join(results_file, 'apigen_api20_trainq_eval.json')
            with open(eval_file) as f:
                eval = json.load(f) 

            dems = defaultdict(list)

            for task_id in data:
                try:
                    steps = data[task_id]['traces']
                    step_index = 0
                    query = data[task_id]['query']
                    correct = bool(eval[task_id]['answer_status'] == "Solved")
                    call_history = []
                    dem_history = []
                    while step_index < len(steps):
                        
                        if steps[step_index]['name'] == 'tool_execution_manager' and 'tool_calls' in list(steps[step_index].keys()):
                            print(steps[step_index].keys())
                            #print(type(steps[step_index]['content']), ast.literal_eval(steps[step_index]['content']))
                            function = steps[step_index]['tool_calls'][0]['function']
                            api_name = function['name'] 
                            dem = api_name +'('
                            args = ast.literal_eval(function['arguments'])
                            for arg in args:

                                dem += f'{arg}={args[arg]}, '
                            
                            dem = dem[:-2] + ')'
                            #print(api_dem)

                            step_index += 1

                            return_val = ast.literal_eval(steps[step_index]['content'])['response']
                            #print('call_history before dict', call_history)
                            dem_dict_ = {
                                "Name of Function": api_name,
                                "Overall Task/Query": query,
                                "Conversation History/Previous Steps": call_history.copy(),
                                "Thought of Agent For This Step" : '',
                                "Demonstration of Function": dem,
                                "Return" : return_val
                            }

                            call_history.append(dem)
                            #print('dem history', call_history)
                            # dict_ = {
                                
                            # }
                            dem_history.append(dem_dict_)

                        step_index += 1

                    for dem_dict_ in dem_history:
                        if 'Evaluation of Demonstration' not in dem_dict_ and use_eval:
                            dem_to_eval = {str(key) : str(dem_dict_[key]) for key in keys_for_online_eval}
                            messages=[
                                {"role": "system", "content": ONLINE_EVAL_SYS_PROMPT},
                                #{"role": "system", "content": 'hello'},
                                {"role": "user", "content": ONLINE_EVAL_USER_PROMPT.format(task = query, traj = dem_history, correct = correct, dem=dem_to_eval)},
                            ] 

                            try:
                                eval = get_gpt_response(messages=messages, model=eval_model_for_dems, max_tokens=4096, seed = seed)
                                dem_dict_['Evaluation of Demonstration'] = eval 
                            except Exception as e:
                                print(e)  
                            
                        
                        dems[api_name].append(dem_dict_)
                        with open(save_file, 'w') as f:
                            json.dump(dems, f) 

                except Exception as e:
                    print(e)  
        elif dataset in ['taubench', 'crmarena']:
            results_file = os.path.join(results_file, f'{seed}_trainq.json')
            with open(results_file) as f:
                trajs = json.load(f)
                    
            if len(trajs) > 0:
                print('there are trajs')
            else:
                print('there are not trajs')
            for traj_index, traj in enumerate(trajs):
                if 'task' not in traj['info']:
                    continue
                print(traj_index, len(trajs))
                correct = traj['reward'] 
                task_id = traj["task_id"]
                user_instruction = traj['info']['task']['instruction']
                #print('passed')
                n_steps = len([dict_ for dict_ in traj['traj'] if dict_['role'] == 'assistant' and 'tool_calls' in dict_])#len(t['info']['task']['actions'])
                #print(n_steps)
                history = []
                index = 1
                dem_history = []
                while index < len(traj['traj']):
                    #print(index)
                    t = traj['traj'][index]
                    #print(t)
                    if t['role'] in ['user', 'assistant']:
            
                        step_string = t['role'] + ': ' 

                        if t['content'] is not None:
                            step_string += t['content']
                            history.append(step_string)
                        elif t['content'] is None and 'tool_calls' in t:
                            #print(t)
                            tool_call = t['tool_calls'][0]['function']['name'] + '('
                            args = json.loads((t['tool_calls'][0]['function']['arguments']))
                            assert isinstance(args, dict), 'not a dict'

                            for a_index, (arg, value) in enumerate(args.items()):
                                tool_call += f'{arg}={value}'
                                if a_index != len(args) - 1:
                                    tool_call += ', '
                            tool_call += ')'
                            step_string += tool_call
                            #print(step_string)
                            dem = {"Name of Function": t['tool_calls'][0]['function']['name'],
                                    "User Instruction" : user_instruction,
                                    "Overall Task/Query": history[0],
                                    #"Number of Steps to Complete Task/Query": n_actions,
                                    #"Step" : f'{index + 1} of {n_actions}',
                                    'Conversation History/Previous Steps': history, 
                                    "Demonstration of Function" : tool_call
                            
                            }
                            index += 1
                            
                            subhistory = [step_string]

                            t = traj['traj'][index]
                            step_string = f'Return: {t["content"]}' 
                            dem["Return"] = t['content']
                            subhistory.append(step_string)
                            dems[t['name']].append(dem)
                            print('adding', t['name'], 'to online dems')
                            history.extend(subhistory)
                            dem_history.append(dem)
                        
                    index += 1
                with open(save_file, 'w') as f:
                    json.dump(dems, f)
                traj_just_calls = [d['Demonstration of Function'] for d in dem_history]
                for dem in dem_history:
                    if 'Evaluation of Demonstration' not in dem and use_eval:
                        # dem_to_eval = {}
                        # for key in keys_for_online_eval:
                        #     if key in dem:
                        #         dems_to_eval[str(key)] = str(dem[key])
                        dem_to_eval = {str(key) : str(dem.get(key, 'None')) for key in keys_for_online_eval if key in dem}
                        messages=[
                            {"role": "system", "content": ONLINE_EVAL_SYS_PROMPT},
                            #{"role": "system", "content": 'hello'},
                            {"role": "user", "content": ONLINE_EVAL_USER_PROMPT.format(task = history[0], traj = traj_just_calls, correct = correct, dem=dem_to_eval)},
                        ] 

                        try:
                            eval_of_dem = get_gpt_response(messages=messages, model=eval_model_for_dems, max_tokens=4096, seed = seed)
                            print('adding eval to dem')
                            dem['Evaluation of Demonstration'] = eval_of_dem
                        except Exception as e:
                            print(e)  
                        
                    
                    dems[dem['Name of Function']].append(dem)
                    with open(save_file, 'w') as f:
                        json.dump(dems, f) 
            else:
                print('failed')

    return dems

LESSON_SYS_PROMPT = '''
You are LLM summarizer that takes in the demonstrations of an API function for various tasks. These demonstrations
were collected from the agent trying to perform the tasks. From these demonstrations, please give some guidelines
and warnings on how to best use the given function. Each demonstration has an evaluation on the use of that function.
The guidelines and warnings generated could be example scenarios of when to use the function or an incorrect ways to use the function the agent should avoid. Your response will be attached to the documentation
of the given API function for the agent to use for unseen tasks.
'''

def getGuidelines(dataset = 'workbench', model_of_gen_doc = 'o3-mini', model_for_lesson = 'o3-mini', model_api_agent = 'o3-mini', **kwargs):
    

    #dataset = kwargs.get('dataset', 'workbench')
    api_func_name = kwargs['api_func_name']
    print('in lesson summary', api_func_name)
    max_tokens = 4096
    numberOfDems = kwargs['numberOfDems']
    seed = kwargs['seed']
    #model_api_agent = kwargs.get('model_api_agent', 'o3-mini')
    online_dems_from_raw_dems = kwargs.get('online_dems_from_raw_dems', False)

    
    sys_prompt = LESSON_SYS_PROMPT
    folder = os.path.join(os.getenv('MAIN_FOLDER'), 'lessons_from_dems', dataset, f'{numberOfDems}_dems',f'{model_api_agent}_for_agent_{model_for_lesson}_for_summarizer_online_dems_from_raw_dems_{online_dems_from_raw_dems}' )
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f'{seed}_lesson.json')
    guidelines = {}

    if os.path.exists(filename):
        #print('generating guidelllines')
        with open(filename, 'r') as f:
            guidelines = json.load(f)


    if api_func_name not in guidelines:
        print('generating guidelines')
        onlinedems = getOnlineDems(dataset = dataset, model_api_agent = model_api_agent, **kwargs)
        if api_func_name not in onlinedems:
            print(api_func_name, 'not in online dems')
            guidelines[api_func_name] = ''
        else:
            user_prompt = f'Below are the demonstrations for the function: {api_func_name} of the dataset {dataset} collected online from the agent: \n' + str(onlinedems[api_func_name])
            user_prompt += f'Based on the demonstrations. Please give guidelines and warnings on how to use {api_func_name} to better help the agent with unseen tasks that may require {api_func_name}.'
            # user_prompt += f'\n The format should be <'
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ]
            guidelines[api_func_name] = get_gpt_response(messages=messages, model=model_for_lesson, max_tokens=max_tokens)
            
        print('guideline generated *********', guidelines[api_func_name])
        with open(filename, 'w') as f:
            json.dump(guidelines, f)

    return guidelines[api_func_name]


def getGenDoc(dataset = 'workbench', model = 'gpt-4o', model_api_agent = 'o3-mini', dems_to_use = None,  **kwargs):
    #dataset = kwargs.get('dataset', 'workbench')
    api_func_name = kwargs['api_func_name']
    #model = kwargs.get('model', 'gpt-4o')
    max_tokens = 4096
    redo = kwargs.get('redo_gen', False)
    numberOfDems = kwargs['numberOfDems']
    seed = kwargs['seed']
    paraphrase = kwargs.get('paraphrase', False)
    include_use_params_in_prompt = kwargs.get('includeParamsExplicitly_gen_doc', True)
    initial_generate_with_online = kwargs.get('initial_generate_with_online', False)
    update = kwargs.get('update', False)
    #model_api_agent = kwargs.get('model_api_agent', 'o3-mini')
    online_dems_from_raw_dems = kwargs.get('from_raw_dems', False)

    print('dataset in gen doc', dataset)

    random.seed(seed)
    #print('in gen doc')
    demssubfolder = str(kwargs['numberOfDems'])

    folder = os.path.join(os.getenv('GENERATED_DOC_BASE_DIR'), dataset, demssubfolder + '_inputsExplicitlyGiven', 
                          #f'max_{max_tokens}'
                          )
    genname = os.path.join(folder, f'{model}_{seed}.json')
    gen_docs = {}
    print(genname)

    file_lock = threading.Lock()

    if os.path.exists(genname):
        #with file_lock:
        with open(genname, 'r') as f:
            gen_docs = json.load(f)

    if not paraphrase and not update:
        #formatted_demonstrations = getDemonstrations(dataset=dataset)
    
        formatted_demonstrations,  test_set = train_test_split_by_api(dataset=dataset, test_size=0.3, random_state=seed)

        
        assert len(formatted_demonstrations.get(api_func_name,[])) >= numberOfDems, f"{api_func_name} does not have {numberOfDems} demonstrations"
        #print('passed assertion')

        if dataset == 'apigen':
            filepath_dems = os.path.join(
                                    os.getenv("MAIN_FOLDER"),
                                    f'seal_train_dems/apigen/{numberOfDems}_dems/'
                                    )
            filepath_dems = os.path.join(filepath_dems, f'{seed}.json')
            with open(filepath_dems, 'r') as f:
                all_dems = json.load(f)
                dems = all_dems[api_func_name]
        else:

            if dems_to_use:
                dems = dems_to_use
            else:
                dems = random.sample(formatted_demonstrations[api_func_name], numberOfDems)
        
        #print(dems)
        #print(dems[0])
        if initial_generate_with_online:
            print('initial generate with online')
            onlinedems = getOnlineDems(dataset = dataset, model = model, model_api_agent = model_api_agent, **kwargs)
            if api_func_name not in onlinedems:
                print(api_func_name, 'using original')
                return gen_docs, None
            #print(onlinedems[api_func_name][0])
            dems.extend(onlinedems[api_func_name])
            demssubfolder += f"_withOnlineDems{'from_raw_dems_self_play' if online_dems_from_raw_dems else ''}_{model_api_agent}_for_api_agent"

        #print(dems)
        numInputTokens = getNumInputTokens(model=model,
                                            dems=dems)
        sys_prompt = DOC_GEN_SYS_PROMPT
        #print('numInputTokens', numInputTokens)


        user_prompt = f'Below are the demonstrations for the function: {api_func_name} of the dataset {dataset}: \n' + str(dems)
        user_prompt = f'\nPlease generate the API documentation for {api_func_name} as described in the system prompt. \n'
        subfolder = 'generated'
        
        if include_use_params_in_prompt:
            listOfUsedParams = getListofUsedParemeters(info = dems)
            user_prompt += f'The input parameters you describe in the document MUST ONLY INCLUDE THESE: {listOfUsedParams}'
            #print(user_prompt)
            demssubfolder += "_inputsExplicitlyGiven"

    elif update:
        print('in updated gen')
        # folder = os.path.join(os.getenv('GENERATED_DOC_BASE_DIR'), dataset, demssubfolder + '_inputsExplicitlyGiven', 
        #                       #f'max_{max_tokens}'
        #                       )
        # genname = os.path.join(folder, f'{model}_{seed}.json')
        # gen_docs = {}
        # if os.path.exists(genname):
        #     #with file_lock:
        #     with open(genname, 'r') as f:
        #         gen_docs = json.load(f)
        assert api_func_name in gen_docs, f"No generated documentation for {api_func_name}"
        gd = gen_docs[api_func_name]['doc']
        print('getting online dems')
        onlinedems = getOnlineDems(dataset= dataset, model = model, model_api_agent = model_api_agent, **kwargs)

        if api_func_name not in onlinedems:
            print(api_func_name, 'has no online dems: using original')
            return gen_docs, None

        sys_prompt = UPDATE_DOC_GEN_SYS_PROMPT
        numInputTokens = getNumInputTokens(model=model,
                                            dems=onlinedems[api_func_name]) + len(gd)

    
        user_prompt = f'Below is the generated documentation for the function: {api_func_name}: \n' + str(gd)
        user_prompt += f'\nBelow are the demonstrations for the function: {api_func_name} of the dataset {dataset}: \n' + str(onlinedems[api_func_name])
        user_prompt = f'\nPlease update the generated API documentation for {api_func_name} as described in the system prompt. \n'

        #subfolder = f'{model_api_agent}_for_api_agent_updated_generated{"_from_raw_dems_self_play" if online_dems_from_raw_dems else ""}'
        
        if include_use_params_in_prompt:
            listOfUsedParams = getListofUsedParemeters(info=gd, mode = 'doc')
            listOfUsedParams += getListofUsedParemeters(info = onlinedems[api_func_name])
                                
            user_prompt += f'The input parameters you describe in the document MUST ONLY INCLUDE THESE: {list(set(listOfUsedParams))}'
            #print(user_prompt)
            demssubfolder += f"{'_online_from_raw_dems_self_play' if online_dems_from_raw_dems else ''}_{model_api_agent}_for_api_agent_for_agent_inputsExplicitlyGiven"
        
    else:
        gt_docs = loadRealDoc(dataset=dataset)
        #numberOfDems = 0
        # for t in gt_docs:
        #     #print(gt_docs[t])
        #     break
        subfolder = 'paraphrased'
        numInputTokens = len(gt_docs[api_func_name])
        sys_prompt = DOC_PARAPHRASE_SYS_PROMPT
        user_prompt = f'''Here is original documentation:\n {gt_docs[api_func_name]} \n 
        For the natural language descriptions of the function, input parameters, and return value, please paraphrase them.
        The paraphrased version should have the same semantic meaning as the original 
        so someone can have the same understanding of the function as if they read the original.
        DO NOT ADD INFORMATION THAT'S NOT IN THE ORIGINAL DOCUMENT!
        ABSOLUTELY DO NOT CHANGE THE NAME OF FUNCTION OR THE NAME OF THE INPUT OR OUTPUT VALUES. FURTHERMORE DO NOT CHANGE THE VALUE 
        TYPE OF THE INPUT AND OUTPUTS.
        '''

 
    messages=[
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


    try:
        if update:
            folder = os.path.join(os.getenv('UPDATED_DOC_BASE_DIR'), 
                            dataset, 
                            demssubfolder, 
                            #f'max_{max_tokens}'
                            )
        else:
            folder = os.path.join(os.getenv("GENERATED_DOC_BASE_DIR"), 
                            dataset, 
                            demssubfolder, 
                            #f'max_{max_tokens}'
                            ) 
    except Exception as e:
        print('making folder failed', e)
    #print('folder before makedirs', folder)
    os.makedirs(folder, exist_ok=True)

    filename = os.path.join(folder, f'{model}_{seed}.json')
    print('reading gen doc from', filename)
    gen_docs = {}
    if os.path.exists(filename):
        #with file_lock:
        with open(filename, 'r') as f:
            gen_docs = json.load(f)
   

    if api_func_name not in gen_docs or redo:

        gen_doc = get_gpt_response(messages=messages, model=model, max_tokens=max_tokens)

        gen_docs[api_func_name] = {'doc': gen_doc, 'input tokens': numInputTokens, 'score' : {}}

        print('saving gen doc to', filename)
        with file_lock:
            with open(filename, 'w') as f:
                json.dump(gen_docs, f)
    else:
    
        print(f'already {"generated" if not paraphrase else "paraphrased"} the doc for {api_func_name} and not redoing')





    return gen_docs, demssubfolder


DOC_COMPARISON_SYS_PROMPT = '''
You are scoring the faithfulness of a generated API documentation of a function. You will be given
the ground truth API documentation and the corresponding generated docoumentation that is meant to
model the ground truth. The generated document should have a similar description of the function and 
similar descriptions of the input and output parameters if any.
Please give a score from 1 to 10, with 10 being exactly similar. Give your reasoning. 
The format of your answer should be as below:
numeric score --- [reasoning].
'''

DOC_COMPARISON_TO_CODE_SYS_PROMPT = '''
You are scoring the faithfulness of a API documentation to the function implementation. You will be given
the API documentation and the function implementation. The documentation should convey what the function does, and how to use the function as well as any input parameters and return values.
Please give a score from 1 to 10, with 10 being that documentation perfectly captures the functionality, and if any, the return values and input parameters. Give your reasoning. 
The format of your answer should be as below:
numeric score --- [reasoning].
'''

def getEnsembleLLMJudgements(ground_truth, gen_text, score_gt = False, compare_to_code = False, code_implementation = None, api_func_name = None):
    g = ground_truth if score_gt else gen_text
        
    if not compare_to_code:
        sys_prompt = DOC_COMPARISON_SYS_PROMPT
        user_prompt = f'''Here is ground truth documentation:\n {ground_truth} \n 
        Here is the generated documentation: {g} \n 
        Please give a score from 0 to 10, with 10 being exactly the same. Give your reasoning.
        Do not penalize too much if the description portions of the documentations do not match exactly word-for-word.
        They should, however, still convey the same semantic meaning describing what the function does.
        The format of your answer should be as below:
        [numeric score] --- [reasoning].
        '''
    else:
        sys_prompt = DOC_COMPARISON_TO_CODE_SYS_PROMPT
        user_prompt = f''' Here is the code impplementation of the function {api_func_name}: \n {code_implementation}\n
        Here is documentation: {g} \n 
        Please give a score from 0 to 10, with 10 being that documentation perfectly captures the functionality, and if any, the return values and input parameters. 
        Give your reasoning. The format of your answer should be as below:
        [numeric score] --- [reasoning].
        '''

    messages=[
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    judgements = []
    for model in [
                    'gpt-4o',
                    'gpt-4o-mini', 
                    'gpt-4-turbo',
                ]:
        
        judgements.append(get_gpt_response(messages=messages, model=model))
    #print(judgements)
    # scores = [float(j.split('---')[0]) for j in judgements]

    return judgements




def getSimilarityScore(ground_truth, gen_text, method = 'openai', compare_to_code = True, code_implementation = None, api_func_name = None, score_gt = False):

    if method == 'openai':
        em_model = 'text-embedding-3-small'
        #gt_embedding = openai.Embedding.create(input = ground_truth, model = 'text-embedding-ada-002')
        #gen_embedding = openai.Embedding.create(input = gen_text, model = 'text-embedding-ada-002')
        client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        gt_embedding = client.embeddings.create(input = [ground_truth], model=em_model).data[0]
        gen_embedding = client.embeddings.create(input = [gen_text], model=em_model).data[0]
        return np.dot(gt_embedding, gen_embedding)/(np.linalg.norm(gt_embedding) * np.linalg.norm(gen_embedding))
    
    elif method == 'sbert':
        print('sbert')
        em_model = SentenceTransformer('all-MiniLM-L6-v2')
        print('got model')
        gt_embedding = em_model.encode(ground_truth, convert_to_tensor = True)
        gen_embedding = em_model.encode(gen_text, convert_to_tensor = True)
        #print(util.pytorch_cos_sim(gt_embedding, gen_embedding))
        return util.pytorch_cos_sim(gt_embedding, gen_embedding).item()
    
    elif method == 'bert':
        print('bert')
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        em_model = BertModel.from_pretrained('bert-base-uncased')
        print('got model')
        gt_tokens = tokenizer(ground_truth, return_tensors='pt')
        gen_tokens = tokenizer(gen_text, return_tensors='pt')
        with torch.no_grad():
            gt_outputs = em_model(**gt_tokens)
            last_hidden_states = gt_outputs.last_hidden_state
            gt_embedding = torch.mean(last_hidden_states, dim=1).numpy()

            gen_outputs = em_model(**gen_tokens)
            last_hidden_states = gen_outputs.last_hidden_state
            gen_embedding = torch.mean(last_hidden_states, dim=1).numpy()
        score = cosine_similarity(gt_embedding, gen_embedding)[0][0]
        #print(score)
        return str(score)
        #print(util.pytorch_cos_sim(gt_embedding, gen_embedding))
        #return util.pytorch_cos_sim(gt_embedding, gen_embedding).item()
    else:
        return getEnsembleLLMJudgements(ground_truth=ground_truth, 
                                        gen_text=gen_text, 
                                        compare_to_code=compare_to_code, 
                                        code_implementation=code_implementation,
                                        api_func_name=api_func_name,
                                        score_gt=score_gt)
    

def loadRealDoc(dataset):
    filename = f'processed_docs/{dataset}.json'

    with open(filename, 'r') as f:
        gt_docs = json.load(f)
    
    if dataset == 'workbench':
        for tool in gt_docs:
            example_start_index = gt_docs[tool][0].find("Example")
            gt_docs[tool][0] = gt_docs[tool][0][:example_start_index]
            #print('new gt', gt_docs[tool])
    return gt_docs

def compareGenRealDoc(dataset, api_func_name, model, methods, redo, max_tokens, numberOfDems, seed, paraphrase = False, includeInputsExplicity = False, update=False, initial_generate_with_online = False, model_api_agent = 'gpt-4o-mini', compare_to_code = True, score_gt = False):


    #print(gt_doc)
    # print('in comapre')
    gen_doc, demssubfolder = getGenDoc(
                                dataset=dataset, 
                                api_func_name=api_func_name, 
                                model=model,
                                max_tokens=max_tokens, 
                                numberOfDems = numberOfDems,
                                seed = seed,
                                redo=redo,
                                paraphrase=paraphrase,
                                include_use_params_in_prompt=includeInputsExplicity,
                                update=update,
                                initial_generate_with_online=initial_generate_with_online,
                                model_api_agent=model_api_agent
                            )
    
    gt_docs = loadRealDoc(dataset=dataset)
    # print(list(gt_docs.keys()))
    gt_doc = gt_docs[api_func_name]
    score = 0

    # if True:
    #     return 0
    if True: #model in ['o3-mini'] or 'gpt' in model:
        for method in methods:
            #print(f'comparing gt against {"generated" if not paraphrase else "paraphrased"} doc with {method}')
            # if method not in gen_doc[api_func_name]['score'] or redo:

            #     gen_doc[api_func_name]['score'][method] = getSimilarityScore(
            #                                                             ground_truth=gt_doc,
            #                                                             gen_text=gen_doc[api_func_name]['doc'],
            #                                                             method=method
            #                                                         )
            # else:

            #     print(f'score by {method} already caluclated')
            
            if compare_to_code:
                if True or 'score_against_code' not in gen_doc[api_func_name] or \
                    method not in gen_doc[api_func_name]['score_against_code'] or\
                      redo:
                    code_implementation = get_function(dataset=dataset, tool_name=api_func_name)
                    if dataset =='workbench':
                        code_implementation = get_function_body(code_implementation)

                    gen_text = gen_doc[api_func_name]['doc']
                    if dataset == 'taubench':
                        gen_text = str(parse_function_doc(gen_text))
                    print(code_implementation)
                    gen_doc[api_func_name].setdefault('score_against_code', {})[method] = getSimilarityScore(
                                                                                            ground_truth=gt_doc,
                                                                                            gen_text=gen_text,
                                                                                            method=method,
                                                                                            compare_to_code = compare_to_code,
                                                                                            code_implementation = code_implementation,
                                                                                            api_func_name=api_func_name,
                                                                                            score_gt=score_gt,
                                                                                        )  
                else:
                    print(f'score against code by {method} already caluclated')               
            
            score = 0#gen_doc[api_func_name]['score'][method]

            if paraphrase:
                subfolder = 'paraphrased'
            elif update:
                subfolder = f'{model_api_agent}_for_api_agent_updated_generated'
            else:
                subfolder = 'generated'

            folder = f'results/{subfolder}_docs_using_history/{dataset}/{demssubfolder}/'

            filename = os.path.join(folder, f'{model}_{seed}.json')
            print('saving to', filename)
            with open(filename, 'w') as f:
                json.dump(gen_doc, f)

    return score


def scoreGT(dataset = 'workbench', api_func_name = 'analytics.create_plot', redo = False):

    gt_docs = loadRealDoc(dataset=dataset)

    file = os.path.join(os.getenv("MAIN_FOLDER"), f'processed_docs/{dataset}_scores.json')
    gt_scores = defaultdict(list)
    if os.path.exists(file):
        print(file)
        with open(file, 'r') as f:
            gt_scores = json.load(f)
    
    code_implementation = get_function(dataset=dataset, tool_name=api_func_name) 

    if dataset =='workbench':
        code_implementation = get_function_body(code_implementation)

    print(code_implementation)
    if api_func_name not in gt_scores or redo:
        gt_scores[api_func_name] = getSimilarityScore(
                                    ground_truth=gt_docs[api_func_name],
                                    gen_text='',
                                    method='llmjudges',
                                    compare_to_code = True,
                                    code_implementation = code_implementation,
                                    api_func_name=api_func_name,
                                    score_gt=True,
                                )
        print(gt_scores[api_func_name])
    else:
        print('comparison to code already done and not redoing')
    
    with open(file, 'w') as f:
        json.dump(gt_scores, f)


  
    




def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",'-d', type=str, default="workbench")
    parser.add_argument("--api_func_name", '-a', type=str, default="analytics.create_plot")
    parser.add_argument("--paraphrase", action="store_true")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--initial_generate_with_online", action="store_true")
    parser.add_argument("--model", '-m', type=str, default="gpt-4o")
    parser.add_argument("--methods", nargs='+', type = str, default=['llmjudges'])
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--numberOfDems", '-nD', type=int, default=1)
    parser.add_argument("--includeInputsExplicitly", '-i', type=int, default=1)
    parser.add_argument("--seed", '-seed', type=int, default=1)
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--model_api_agent", type=str, default='o3-mini')
    parser.add_argument("--compare_gt_to_code", action = 'store_true')
    args = parser.parse_args()
    return args




if __name__ == '__main__':
    
    load_dotenv(".env")
    args = parse_args()
    print(args.dataset)
    functions = [args.api_func_name]

    if args.api_func_name == 'all':
        
        demonstrations = getDemonstrations(args.dataset)
        if args.paraphrase:
            args.numberOfDems = 0
        functions = [f for f in demonstrations if len(demonstrations[f]) >= args.numberOfDems]
        print(len(functions))
    #print(functions)
    #print(len(functions))
    for index, f in enumerate(functions):
        #print(index, f, len(functions))
        try:
            if not args.compare_gt_to_code:
                score = compareGenRealDoc(
                                        dataset=args.dataset,
                                        api_func_name=f,
                                        model = args.model,
                                        methods=args.methods,
                                        max_tokens=args.max_tokens,
                                        numberOfDems=args.numberOfDems,
                                        seed = args.seed,
                                        redo = args.redo,
                                        paraphrase=args.paraphrase,
                                        includeInputsExplicity=args.includeInputsExplicitly,
                                        update=args.update,
                                        initial_generate_with_online=args.initial_generate_with_online,
                                        model_api_agent=args.model_api_agent,
                                        compare_to_code=True
                                    )
            else:

                scoreGT(args.dataset, f)

        except Exception as e:
            #print(e)
            traceback.print_exc()
    #print(score)
