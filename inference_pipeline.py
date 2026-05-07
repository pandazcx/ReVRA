#!/usr/bin/env python3
import os
import yaml
import torch
import glob
import cv2
from pathlib import Path
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info
from utils import init_log, prepare_frames, get_subdir_level, scan_folder, clean_up, copy_files, is_low_resolution, is_high_resolution, DEGS
from tools_invoke import run_restoration
import prompts
import json
from experience_tasks_utils import VLMExperienceDB


class UGC_Video_Agent:
    
    def __init__(self, config_path: str):

        self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(f"no config file: {config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        self.output_path = Path(self.config.get('output_path'))
        self.result_dir = Path(self.config.get('result_path'))

        print("Preparing Output Directory ...")
        self.output_path.mkdir(parents=True, exist_ok=True)
        

        self._init_module()

        print("Initializing Logger ...")
        self.logger, self.logger_path = init_log(self.output_path, self.config)


        if self.config.get('experience'):
            self.experience_cfg = self.config.get('experience')
            print("Initializing Experience Database ...")
            self._init_experience()
    
    def _init_experience(self):

        self.experience_db = VLMExperienceDB(self.experience_cfg['db_dir'], self.experience_cfg['target_m'])
    
    def _prepare_dirs(self):

        self.run_dir = self.output_path / self.input_path.stem
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.src_dir = self.run_dir / "src"
        self.src_dir.mkdir(parents=True, exist_ok=True)
        self.result_path = self.result_dir / self.input_path.stem
        self.result_path.mkdir(parents=True, exist_ok=True)


    
    def _init_module(self):

        self.max_frames = self.config.get('max_frames', 30)
        print("Initializing Evaluation VLM ...")
        cfg = self.config.get('eval_vlm', {})
        model_path = cfg.get('model_path')
        
        bnb_config = BitsAndBytesConfig(**cfg.get('construct', {}).get('bnb_config', {}))
        construct_cfg = {k: v for k, v in cfg.get('construct', {}).items() if k != 'bnb_config'}
        
        self.eval_vlm_processor = AutoProcessor.from_pretrained(model_path)
        self.eval_vlm = AutoModelForImageTextToText.from_pretrained(
            model_path, quantization_config=bnb_config, **construct_cfg
        )
        
        self.eval_cfg = cfg.get('inference', {})

        print("Initializing Comparison VLM ...")
        cfg = self.config.get('compare_vlm', {})
        model_path = cfg.get('model_path')
        bnb_config = BitsAndBytesConfig(**cfg.get('construct', {}).get('bnb_config', {}))
        construct_cfg = {k: v for k, v in cfg.get('construct', {}).items() if k != 'bnb_config'}
        self.compare_vlm_processor = AutoProcessor.from_pretrained(model_path)
        self.compare_vlm = AutoModelForImageTextToText.from_pretrained(
            model_path, quantization_config=bnb_config, **construct_cfg
        )
        self.compare_cfg = cfg.get('inference', {})



    def run(self, input_path: str, experience_mode: bool = False):
        self.execution_cfg = self.config.get('execution', {})
        self.input_path = Path(input_path) if input_path else None
        self.experience_mode = experience_mode


        self._prepare_dirs()
        self.logger.info("="*30)
        self.logger.info(f"Created run directory: {self.run_dir}")
        self.logger.info("="*30)

        sampled_frames = prepare_frames(self.input_path, self.src_dir, self.result_path, self.eval_cfg.get('num_sample'), self.max_frames)
        self.logger.info(f"Sampled {len(sampled_frames)} frames to {self.src_dir}")
        pipeline = self.greedy_run(self.run_dir)
        print('Done!')
        self.logger.info("="*30)
        if pipeline:
            self.logger.info("Final result:" + "->".join(str(p) for p in pipeline))
        else:
            self.logger.info("Final result: src")
        self.logger.info("="*30)
            



    def default_task(self, task):
        if not task:
            return
        self.logger.info(f"Executing default task: {task}")
        sub_dir = self.run_dir / task
        state_src_dir = scan_folder(self.run_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)
        tools_list = self._execute(state_src_dir, sub_dir)
        print(f"State dir:{state_src_dir}, Tools list for {task}: {tools_list}")
        best_tool = self._choose_best(sub_dir, tools_list, task)
        # best_tool = self._choose_best(sub_dir, tools_list, None)
        self.logger.info(f"Best tool for default task {task}: {best_tool.name}")
        clean_up(root=sub_dir, keep=best_tool)
        return best_tool



    def greedy_run(self, work_dir):
        completed = set()

        pipeline = []
        processed_idx = 0
        state_src_dir = scan_folder(work_dir)
        vision_emb, output, ref_task = self._eval_by_vlm(state_src_dir)
        self.logger.info(f"Idx{processed_idx} State dir:{state_src_dir}, Evaluation VLM output: {output}")
        agenda = list(degs for degs, value in output.items() if (value and degs not in completed))
        pre_src = 'src'
        while agenda:
            best_tool_map = {}
            for deg in agenda:
                sub_dir = work_dir / deg
                sub_dir.mkdir(parents=True, exist_ok=True)
                tools_list = self._execute(state_src_dir, sub_dir)
                # print(f"Idx{processed_idx} State dir:{state_src_dir}, Tools list for {deg}: {tools_list}")
                best_tool = self._choose_best(sub_dir, tools_list, deg)
                self.logger.info(f"Idx{processed_idx} State dir:{state_src_dir}, Best tool for {deg}: {best_tool.name}")
                best_tool_map[deg] = best_tool.name
                clean_up(root=sub_dir, keep=best_tool)
            
            best_order_dir = self._choose_best(work_dir, [*agenda, str(pre_src)], None)
            best_order = best_order_dir.name
            self.logger.info(f"Idx{processed_idx} Work dir:{work_dir}, Best task order: {best_order}")
            clean_up(root=work_dir, keep=best_order_dir)

            

            # self.logger.info(f"Idx{processed_idx} Work dir:{work_dir}, Cleaned up, kept: {best_order}")
            if best_order == pre_src:
                if ref_task != 'no degradation':
                    self.experience_db.add(vision_emb, 'no degradation')
                    self.logger.info(f"Idx{processed_idx} State dir:{state_src_dir}, Experience added: no degradation")
                self.logger.info(f"Idx{processed_idx} State dir:{state_src_dir}, Best tool is presrc: {pre_src}")
                break
            if best_order != ref_task:
                self.experience_db.add(vision_emb, best_order)
                self.logger.info(f"Idx{processed_idx} State dir:{state_src_dir}, Experience added: {best_order}")
            completed.add(best_order)
            pipeline.append(best_tool_map[best_order])
            pre_src = best_tool_map[best_order]
            
            processed_idx += 1
            
            work_dir = best_order_dir
            state_src_dir = scan_folder(work_dir)
            vision_emb, output, ref_task = self._eval_by_vlm(state_src_dir)
            self.logger.info(f"Idx{processed_idx} State dir:{state_src_dir}, Evaluation VLM output: {output}")
            agenda = list(degs for degs, value in output.items() if (value and degs not in completed))
            

        if processed_idx == 0:
            default_tool = self.default_task(self.execution_cfg.get('default_task'))
            if default_tool != 'src':
                pipeline.append(default_tool)

        return pipeline

    def _execute(self, input_dir, output_dir):
        deg = output_dir.name
        tools_list = []
        
        task_tool_map = self.execution_cfg.get('task_tool_map', {})
        for tool in task_tool_map.get(deg, []):
            tool_name = tool[0] + '-' + tool[1]
            tools_list.append(tool_name)
            tool_output_path = output_dir / tool_name
            tool_output_path.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"Tool {tool_name} started!")
            run_restoration(tool[0], tool[1], 1, str(input_dir.resolve()), str(tool_output_path.resolve()))
            self.logger.info(f"Tool {tool_name} completed!")
        return tools_list

    
    def _eval_by_vlm(self, input_dir):


        input_frames = [str(p) for p in input_dir.iterdir() if p.is_file()]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": prompts.eval_system_message}]},
            {"role": "user", "content": [
                {"type": "video", "video": input_frames, "fps": self.eval_cfg.get('fps'),
                "min_pixels": self.eval_cfg.get('MIN_PIXELS'), "max_pixels": self.eval_cfg.get('MAX_PIXELS'),
                "total_pixels": self.eval_cfg.get('TOTAL_PIXELS')},
                {"type": "text", "text": prompts.evaluate_prompt_head + prompts.evaluate_prompt_tail_noref}
            ]}
        ]

        images, videos, video_kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        videos, video_metadatas = zip(*videos) if videos else (None, None)
        text = self.eval_vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.eval_vlm_processor(text=text, images=images, videos=list(videos) if videos else None,
                        video_metadata=list(video_metadatas) if video_metadatas else None,
                        do_resize=False, return_tensors="pt", **video_kwargs)
        inputs = inputs.to(self.eval_vlm.device)

        with torch.inference_mode():

            if 'video_grid_thw' in inputs and inputs['video_grid_thw'] is not None:
                grid_thw = inputs['video_grid_thw']
            else:
                grid_thw = inputs['image_grid_thw']

            pixel_values_videos = inputs.get('pixel_values_videos')
            pixel_values_images = inputs.get('pixel_values')
            if pixel_values_videos is not None:
                pixel_values = pixel_values_videos
            elif pixel_values_images is not None:
                pixel_values = pixel_values_images
            else:
                raise ValueError("wrong")

            vision_emb = self.eval_vlm.visual(pixel_values, grid_thw=grid_thw)[0].cpu()
            del pixel_values
            torch.cuda.empty_cache()

            if self.experience_mode:
                references = self._query_experience(vision_emb) 
                reference_task = references[0] if references else None
                self.logger.info(f"Found references in experience database: {references}")
                if reference_task: 
                    messages[1]["content"][1]["text"] = \
                        prompts.evaluate_prompt_head + \
                        prompts.evaluate_prompt_ref + \
                        reference_task + '.\n' + \
                        prompts.evaluate_prompt_tail_ref

                    text = self.eval_vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = self.eval_vlm_processor(text=text, images=images, videos=list(videos) if videos else None,
                                    video_metadata=list(video_metadatas) if video_metadatas else None,
                                    do_resize=False, return_tensors="pt", **video_kwargs)
                    inputs = inputs.to(self.eval_vlm.device)

            
            generated = self.eval_vlm.generate(**inputs, max_new_tokens=self.eval_cfg.get('max_new_tokens'), do_sample=self.eval_cfg.get('do_sample'),
                                    pad_token_id=self.eval_vlm_processor.tokenizer.pad_token_id)

        

        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        output = self.eval_vlm_processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        output = json.loads(output)
        if is_low_resolution(input_frames[0], 
            min_width=self.eval_cfg.get('low_resolution').get('min_width'), 
            min_height=self.eval_cfg.get('low_resolution').get('min_height')):
            output['low_resolution'] = True

        del inputs, generated
        torch.cuda.empty_cache()
        return vision_emb, output, reference_task

    def _query_experience(self, vision_emb):
        results = self.experience_db.query(vision_emb)
        return results

    def _compare_by_vlm(self, video_folder_A: Path, video_folder_B: Path, attention: str = None):
        frames_A = [str(p) for p in scan_folder(video_folder_A).iterdir() if p.is_file()]
        frames_B = [str(p) for p in scan_folder(video_folder_B).iterdir() if p.is_file()]
        prompt = prompts.compare_prompt_tools.format(deg=attention) if attention else prompts.compare_prompt_overall
        messages = [
            {"role": "system", "content": [{"type": "text", "text": prompts.compare_system_message}]},
            {"role": "user", "content": [
                {"type": "text", "text": "Video A:"},
                {"type": "video", "video": frames_A, "fps": self.compare_cfg.get('fps'),
                 "min_pixels": self.compare_cfg.get('MIN_PIXELS'), "max_pixels": self.compare_cfg.get('MAX_PIXELS'),
                 "total_pixels": self.compare_cfg.get('TOTAL_PIXELS')},
                {"type": "text", "text": "Video B:"},
                {"type": "video", "video": frames_B, "fps": self.compare_cfg.get('fps'),
                 "min_pixels": self.compare_cfg.get('MIN_PIXELS'), "max_pixels": self.compare_cfg.get('MAX_PIXELS'),
                 "total_pixels": self.compare_cfg.get('TOTAL_PIXELS')},
                {"type": "text", "text": prompt}
            ]}
        ]
        

        images, videos, video_kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        videos, video_metadatas = zip(*videos) if videos else (None, None)
        

        text = self.compare_vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.compare_vlm_processor(text=text, images=images, videos=list(videos) if videos else None,
                                         video_metadata=list(video_metadatas) if video_metadatas else None,
                                         do_resize=False, return_tensors="pt", **video_kwargs)
        inputs = inputs.to(self.compare_vlm.device)
        

        with torch.inference_mode():
            generated = self.compare_vlm.generate(**inputs, max_new_tokens=self.compare_cfg.get('max_new_tokens'),
                                               do_sample=self.compare_cfg.get('do_sample'),
                                               pad_token_id=self.compare_vlm_processor.tokenizer.pad_token_id)
        

        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, generated)]
        output = self.compare_vlm_processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        del inputs, generated
        torch.cuda.empty_cache()
        
        conclusion = output.split('Conclusion:')[-1]
        conclusion = conclusion.strip()
        if conclusion in ['video A', 'video a', 'Video A', 'Video a']:
            result = video_folder_A
            print("Video A is better")
        else:
            result = video_folder_B 
            print("Video B is better")
        self.logger.info(f"Vlm Compare Result:")
        self.logger.info(output)
        self.logger.info(f"Conclusion:{conclusion}, Result: {result}")
        return result
    
    def _choose_best(self, search_dir, search_list, attention):

        valid_list = []
        for s in search_list:
            if (search_dir / s).exists() and any((search_dir / s).iterdir()):
                valid_list.append(s)
            else:
                self.logger.info(f"Skipping empty folder: {s}")

        best_video_folder = search_dir / valid_list[0]
        for i in range(1, len(valid_list)):
            cur_video_folder = search_dir / valid_list[i]
            best_video_folder = self._compare_by_vlm(best_video_folder, cur_video_folder, attention)
        return best_video_folder

