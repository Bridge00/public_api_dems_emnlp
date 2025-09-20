from typing import List, Dict, Any, Tuple, Union, Optional
import re
import os
import random
from utils.doc_gen import getGuidelines, getGenDoc, getListofUsedParemeters
import traceback
import ast
import json

selected_keys = [
                        "Name of Function", 
                        "Overall Task/Query", 
                         "Overall Task/Query",
                        "Conversation History/Previous Steps",
                        "Thought of Agent For This Step",
                        "Demonstration of Function", 
                        "Evaluation of Demonstration",
                        "Return"
                        ]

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

def parse_raw_dems_json(dems_of_func, tool_name):
    params = getListofUsedParemeters(dems_of_func)
    # dems_to_with_shorter_history = []
    for index, dems in enumerate(dems_of_func):
    
        history_length = len(dems_of_func[index]['Conversation History/Previous Steps'])
        dems_of_func[index]['Conversation History/Previous Steps'] = dems_of_func[index]['Conversation History/Previous Steps'][max(-1*history_length, -3):]

    return {'type' : 'function',
            "function": {
            "name": tool_name,
            "description": str(dems_of_func),
            "parameters": {
                "type": "object",
                "properties":   { p : {'type' : 'object', 'description': "Description unavailable"} for p in params},
            }
        }
    }

def getInfo(tool, dataset = 'taubench', use_gt_doc = True, 
            include_examples_in_gt_doc = False, 
            numberOfDems = 10, raw_dems = False,
            model_of_gen_doc = 'gpt-4o-mini', max_tokens_of_gen_doc = 4096, 
              seed_of_gen_doc = 1, includeParamsExplicitly_gen_doc = True, 
              redo_gen = False, traindems = None, initial_generate_with_online = False, 
              update = False, model_for_api_agent = 'gpt-4o-mini', use_online_raw_dems = False, 
              onlinedems = None, online_dems_from_raw_dems = False, attach_dems = False, attach_lessons = False,
              selected_dems = False):
    #print('update in get info', update)
    if dataset == 'taubench':
        tool_name = tool.get_info()["function"]["name"] 
        tool_gt = tool.get_info()
    elif dataset == 'workbench':
        tool_name = tool.name
        if not include_examples_in_gt_doc:
       
            example_start_index = tool.description.find("Example")
            tool_gt = tool.description[:example_start_index]
        else:
            tool_gt = tool.description
            #tools[index].description = tools[index].description[:example_start_index]
    else: 
        tool_name = tool.__name__
        tool_gt = tool.__info__
    
    if not use_gt_doc:
        random.seed(seed_of_gen_doc)

        sampled_train_dems = None
        if len(traindems.get(tool_name, [])) >= numberOfDems:
            sampled_train_dems = random.sample(traindems[tool_name], numberOfDems)
            if raw_dems:
                print('using dems')
    
                if not use_online_raw_dems or tool_name not in onlinedems:
      
                    print('returning parse of just expert dems')
            
                else:
                    print('returning parse of expert and experience dems')
                    online_dems_with_selected_keys = [{key:dem[key] for key in selected_keys} for dem in onlinedems[tool_name]]
                    sampled_train_dems = random.sample(online_dems_with_selected_keys, min(25, len(online_dems_with_selected_keys) ))
                
                if dataset != ['workbench']:
                    return parse_raw_dems_json(dems_of_func=sampled_train_dems, tool_name=tool_name)
                else:
                    description = str(sampled_train_dems)
                    list_of_dems = ast.literal_eval(description)
                    list_of_dems_formatted = []
                    for i, item in enumerate(list_of_dems):
                        
                        formatted_item = str(item).replace("{", "").replace("}", "").replace("'", "")
                        
                        formatted_item = f"Demonstration #{i+1}: {formatted_item}"
                        list_of_dems_formatted.append(formatted_item)

                
                    l = getListofUsedParemeters(traindems[tool.name])
                    param_string = f'Parameters\n{"\nDescription of Function Unavailable\n".join(l)}'
                    param_string += "\nDescription of Parameter Unavailable\n" 
                    return f'''
                    Description of {tool.name} unavailable.
                    {param_string}
                    Here is a list of demonstrations of the function being used for differen tasks {tool.name}:
                    -----------
                    {list_of_dems_formatted}
                    -----------
                    Please use these demonstrations to understand how to use {tool.name}.
                    '''
                 
            else:

                try:

                    gen_doc, _ = getGenDoc(
                                    dataset=dataset, 
                                    api_func_name=tool_name, 
                                    model=model_of_gen_doc,
                                    max_tokens=max_tokens_of_gen_doc, 
                                    numberOfDems=numberOfDems,
                                    seed=seed_of_gen_doc,
                                    redo=redo_gen,
                                    paraphrase=False,
                                    include_use_params_in_prompt=includeParamsExplicitly_gen_doc,
                                    initial_generate_with_online = initial_generate_with_online, 
                                    update = update,
                                    model_api_agent=model_for_api_agent,
                                    from_raw_dems=online_dems_from_raw_dems,
                                    dems_to_use=sampled_train_dems,
                                    save=False
                                )
                    print(tool_name, 'has gen doc')
                    if dataset != 'workbench':
                        description = parse_function_doc(gen_doc[tool_name]['doc'])
                    else:
                        description = gen_doc[tool_name]['doc']

                        match = re.search(r'Input Parameters(?:\s*\(.*?\))?\s*([\s\S]+?)\s*(?=\n\s*-|$)', description, re.DOTALL)
                                        
                        updated_string = description
                        if match:
                            print('match found')
                            parameters_text = match.group(1)  
                            parameters_text = parameters_text.split('Return')[0]
                            lines = parameters_text.split('\n')

                            parameters_dict = {}

                            for line in lines:

                                if line.strip() and line.strip() not in ["{", "}"]:  
                                    line = line.lstrip('- ').strip()
                                    #print('line split error' ,line.split(':', 1))
                                    param, param_description = line.split(':', 1)
                                       
                                    param = param.strip()  
                                    param_description = param_description.strip() 
                                    parameters_dict[param] = param_description

                            # Convert dictionary to a valid JSON string
                            json_string = json.dumps(parameters_dict)
                            #print(json_string)
                            params = json.loads(json_string)

                            formatted_output = "Parameters:\n"
                            for key, value in params.items():
                                # Split the value into type and description
                                parts = value.split('.', 2)
                                type_info = '. '.join(parts[:2])
                                param_description = parts[2].strip() if len(parts) > 2 else ""
                                
                                formatted_output += f"{key}: {type_info}.\n"
                                if param_description:
                                    formatted_output += f"{param_description}\n"

                            # Replace the original substring in the input string with the formatted output
                            description = description.replace(match.group(0), formatted_output) 

                    additional_info = ''
                    if attach_dems: 
                        print('attach dems')
                        additional_info = '\n\n Examples \n ---------- \n'
                        for dem in sampled_train_dems:
                            additional_info += f'>>> {dem['Demonstration of Function']} \n' 


                    if attach_lessons:
                        print('attach lessons')

                        guideline_for_api = getGuidelines(
                                        dataset='taubench', 
                                        api_func_name=tool_name, 
                                        numberOfDems=numberOfDems,
                                        seed=seed_of_gen_doc,
                                        model_for_lesson=model_of_gen_doc,
                                        model_api_agent=model_for_api_agent,
                                        online_dems_from_raw_dems=online_dems_from_raw_dems
                                    )
                      
                        if guideline_for_api != '':
                            additional_info = f'\n\n Guidelines \n --------- \n'

                            additional_info += guideline_for_api

                    if dataset == 'workbench':
                        description += additional_info
                    else:
                        description['function']['description'] += additional_info


                    return description

                    
                except Exception as e:
                    print('in exception', tool_name, e)
                    print(tool_name, traceback.format_exc())
                    return None
        else:
            print(tool_name, 'not enough dems')
            return None
    else:
        print('using gt doc')

        return tool_gt
    


def getFolderName(base_folder, **kwargs):

    folder = base_folder
    c = "_online_from_raw_dems_self_play" if kwargs.get('online_dems_from_raw_dems', False) else ""
    
    
    selected_dems_string = '_selected' if kwargs.get('selected_dems', False) else ''
    
    if kwargs.get('use_gt_doc', False):
        folder = os.path.join(folder,
                        f'use_ground_truth_doc',
                        f'with{"" if kwargs['include_examples_in_gt_doc'] else "out"}_examples',
                        f'seed_{kwargs['seed_of_gen_doc']}'
                    )

              
    elif kwargs['raw_dems']:

        folder = os.path.join(folder,
                        f'{kwargs['numberOfDems']}{selected_dems_string}_dems',
                    f"{'online_' if kwargs.get('use_online_raw_dems', False) else ''}raw_dems{c}_{kwargs['seed_of_gen_doc']}",
        )    
    else:
        folder = os.path.join(folder,
                        f'{kwargs['numberOfDems']}{selected_dems_string}_dems',
                    os.path.join(
                        #f'max_{kwargs['max_tokens_of_gen_doc']}',
                                f'{kwargs['model_of_gen_doc']}_{kwargs['seed_of_gen_doc']}'),
        )
    
        if kwargs['attach_dems_to_gen_doc']:
            folder = os.path.join(folder, 'attached_offline_dems')
        if kwargs['attach_lessons']:
            folder = os.path.join(folder, f'attached_lessons{c}')
        if kwargs['update']:
            folder = os.path.join(folder, f'updated{c}')
        if kwargs['initial_generate_with_online']:
            folder = os.path.join(folder, f"generated_with_online_dems_from_scratch{c}")

    return folder