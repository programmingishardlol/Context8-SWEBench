#!/usr/bin/env python3

"""This script runs inference on SWE-bench datasets using ChatGPT via MCP (Model Context Protocol).
It integrates with MCP servers to use ChatGPT for generating patches for SWE-bench tasks.
"""

import json
import re
import os
import time
import dotenv
import traceback
from pathlib import Path
from tqdm.auto import tqdm
import numpy as np
from datasets import load_dataset, load_from_disk
from swebench.inference.make_datasets.utils import extract_diff
from unidiff import PatchSet, UnidiffParseError
from argparse import ArgumentParser
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
dotenv.load_dotenv()

try:
    # Try importing MCP library - the exact import path may vary
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError:
        # Alternative import paths
        try:
            from mcp.client import ClientSession
            from mcp.client.stdio import StdioServerParameters, stdio_client
        except ImportError:
            # If MCP library structure is different, users can modify this
            raise ImportError("MCP library not found. Install with: pip install mcp")
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False
    logger.warning("MCP library not available. Install with: pip install mcp")


def _fallback_text(example):
    issue = example.get("problem_statement", "")
    hints = example.get("hints_text", "")
    text = [
        "You are a coding assistant. Produce a single git patch that fixes the issue.",
        "<issue>",
        issue,
        "</issue>",
    ]
    if hints:
        text += ["<hints>", hints, "</hints>"]
    text.append("Respond with a single patch file.")
    return {"text": "\n".join(text)}


def _is_valid_patch(patch_text: str) -> bool:
    if not patch_text or not patch_text.strip():
        return False
    if "diff --git " not in patch_text and ("--- a/" not in patch_text or "+++ b/" not in patch_text):
        return False
    try:
        PatchSet(patch_text)
        return True
    except (UnidiffParseError, ValueError, IndexError):
        return False


def _extract_unified_diff(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"```(?:diff)?", "", text)
    cleaned = cleaned.replace("```", "").strip()
    idx = cleaned.find("diff --git ")
    if idx == -1:
        idx = cleaned.find("--- a/")
    if idx == -1:
        return ""
    return cleaned[idx:].strip()


STRICT_DIFF_INSTRUCTIONS = (
    "Respond with a single unified diff only. Do not include explanations, prose, "
    "or code fences. The diff must start with 'diff --git' and include proper "
    "'--- a/...' and '+++ b/...' headers."
)


async def call_chatgpt_via_mcp(
    session: ClientSession,
    system_message: str,
    user_message: str,
    model_name: str = "gpt-4",
    temperature: float = 0.2,
    max_tokens: int = 4096,
) -> tuple[str, dict]:
    """
    Calls ChatGPT via MCP to generate a completion.
    
    Args:
        session: MCP client session
        system_message: System prompt
        user_message: User prompt
        model_name: Model to use (e.g., "gpt-4", "gpt-4-turbo")
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        
    Returns:
        Tuple of (completion_text, usage_info)
    """
    try:
        # Use MCP tools to call ChatGPT
        # This assumes the MCP server exposes a chat completion tool
        result = await session.call_tool(
            "chat_completion",
            arguments={
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_message},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        
        # Extract completion from MCP response
        if hasattr(result, "content"):
            completion = result.content[0].text if isinstance(result.content, list) else result.content
        else:
            completion = str(result)
            
        usage_info = {
            "input_tokens": getattr(result, "usage", {}).get("prompt_tokens", 0),
            "output_tokens": getattr(result, "usage", {}).get("completion_tokens", 0),
        }
        
        return completion, usage_info
    except Exception as e:
        logger.error(f"Error calling ChatGPT via MCP: {e}")
        traceback.print_exc()
        raise


def mcp_inference(
    test_dataset,
    model_name_or_path,
    output_file,
    mcp_server_path,
    mcp_server_args,
    existing_ids,
    max_cost,
    temperature=0.2,
    max_tokens=4096,
):
    """
    Runs inference on a dataset using ChatGPT via MCP.
    
    Args:
        test_dataset: The dataset to run inference on
        model_name_or_path: Model name (e.g., "gpt-4", "gpt-4-turbo")
        output_file: Path to output file
        mcp_server_path: Path to MCP server executable
        mcp_server_args: Arguments for MCP server
        existing_ids: Set of already processed instance IDs
        max_cost: Maximum cost (not used for MCP, but kept for compatibility)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
    """
    if not MCP_AVAILABLE:
        raise ImportError(
            "MCP library not available. Install with: pip install mcp"
        )
    
    # Setup MCP server parameters
    server_params = StdioServerParameters(
        command=mcp_server_path,
        args=mcp_server_args.split() if mcp_server_args else [],
    )
    
    basic_args = {
        "model_name_or_path": model_name_or_path,
    }
    
    print(f"Processing {len(test_dataset)} instances")
    
    # Connect to MCP server
    max_patch_attempts = 3
    async def process_dataset():
        total_instances = 0
        with open(output_file, "a+") as f:
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    # Initialize the session
                    await session.initialize()
                    
                    for datum in tqdm(test_dataset, desc=f"Inference for {model_name_or_path}"):
                        instance_id = datum["instance_id"]
                        if instance_id in existing_ids:
                            continue
                        
                        output_dict = {"instance_id": instance_id}
                        output_dict.update(basic_args)
                        
                        # Prepare the prompt
                        text_input = datum["text"]
                        system_message = text_input.split("\n", 1)[0] if "\n" in text_input else ""
                        user_message = text_input.split("\n", 1)[1] if "\n" in text_input else text_input
                        user_message = f"{user_message}\n\n{STRICT_DIFF_INSTRUCTIONS}\n"
                        
                        try:
                            last_completion = None
                            last_patch = None
                            last_usage = None
                            for _ in range(max_patch_attempts):
                                completion, usage_info = await call_chatgpt_via_mcp(
                                    session,
                                    system_message,
                                    user_message,
                                    model_name=model_name_or_path,
                                    temperature=temperature,
                                    max_tokens=max_tokens,
                                )
                                patch = extract_diff(completion)
                                if not _is_valid_patch(patch):
                                    patch = _extract_unified_diff(completion)
                                last_completion = completion
                                last_patch = patch
                                last_usage = usage_info
                                if _is_valid_patch(patch):
                                    break

                            output_dict["full_output"] = last_completion
                            output_dict["model_patch"] = last_patch
                            output_dict["patch_valid"] = _is_valid_patch(last_patch)
                            output_dict["usage"] = last_usage

                            print(json.dumps(output_dict), file=f, flush=True)
                            total_instances += 1

                        except Exception as e:
                            logger.error(f"Error processing instance {instance_id}: {e}")
                            traceback.print_exc()
                            # Save error info
                            output_dict["full_output"] = None
                            output_dict["model_patch"] = None
                            output_dict["error"] = str(e)
                            print(json.dumps(output_dict), file=f, flush=True)
                            continue
        
        print(f"Processed {total_instances} instances")
    
    # Run async processing
    import asyncio
    asyncio.run(process_dataset())


def mcp_inference_simple(
    test_dataset,
    model_name_or_path,
    output_file,
    mcp_server_url,
    existing_ids,
    max_cost,
    temperature=0.2,
    max_tokens=4096,
):
    """
    Simplified version that uses HTTP-based MCP server.
    
    Args:
        test_dataset: The dataset to run inference on
        model_name_or_path: Model name
        output_file: Path to output file
        mcp_server_url: URL of MCP server (e.g., "http://localhost:8010/mcp")
        existing_ids: Set of already processed instance IDs
        max_cost: Maximum cost
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
    """
    import requests
    
    basic_args = {
        "model_name_or_path": model_name_or_path,
    }
    
    total_instances = 0
    print(f"Processing {len(test_dataset)} instances")
    
    with open(output_file, "a+") as f:
        for datum in tqdm(test_dataset, desc=f"Inference for {model_name_or_path}"):
            instance_id = datum["instance_id"]
            if instance_id in existing_ids:
                continue
            
            output_dict = {"instance_id": instance_id}
            output_dict.update(basic_args)
            
            # Prepare the prompt
            text_input = datum["text"]
            system_message = text_input.split("\n", 1)[0] if "\n" in text_input else ""
            user_message = text_input.split("\n", 1)[1] if "\n" in text_input else text_input
            
            try:
                # Call MCP server via HTTP
                response = requests.post(
                    mcp_server_url,
                    json={
                        "method": "tools/call",
                        "params": {
                            "name": "chat_completion",
                            "arguments": {
                                "model": model_name_or_path,
                                "messages": [
                                    {"role": "system", "content": system_message},
                                    {"role": "user", "content": user_message},
                                ],
                                "temperature": temperature,
                                "max_tokens": max_tokens,
                            },
                        },
                    },
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()
                
                # Extract completion
                if "result" in result and "content" in result["result"]:
                    completion = result["result"]["content"][0]["text"]
                else:
                    completion = str(result)
                
                output_dict["full_output"] = completion
                output_dict["model_patch"] = extract_diff(completion)
                
                print(json.dumps(output_dict), file=f, flush=True)
                total_instances += 1
                
            except Exception as e:
                logger.error(f"Error processing instance {instance_id}: {e}")
                traceback.print_exc()
                output_dict["full_output"] = None
                output_dict["model_patch"] = None
                output_dict["error"] = str(e)
                print(json.dumps(output_dict), file=f, flush=True)
                continue
    
    print(f"Processed {total_instances} instances")


def main(
    dataset_name_or_path,
    split,
    model_name_or_path,
    shard_id,
    num_shards,
    output_dir,
    mcp_server_path=None,
    mcp_server_url=None,
    mcp_server_args="",
    model_args=None,
    max_cost=None,
    temperature=0.2,
    max_tokens=4096,
):
    """
    Main function to run MCP-based inference.
    
    Args:
        dataset_name_or_path: HuggingFace dataset name or local path
        split: Dataset split to use
        model_name_or_path: Model name (e.g., "gpt-4", "gpt-4-turbo")
        shard_id: Shard ID for parallel processing
        num_shards: Number of shards
        output_dir: Output directory
        mcp_server_path: Path to MCP server executable (for stdio)
        mcp_server_url: URL of MCP server (for HTTP)
        mcp_server_args: Arguments for MCP server
        model_args: Additional model arguments
        max_cost: Maximum cost
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
    """
    if not MCP_AVAILABLE and mcp_server_path:
        raise ImportError(
            "MCP library not available. Install with: pip install mcp"
        )
    
    if shard_id is None and num_shards is not None:
        logger.warning(
            f"Received num_shards={num_shards} but shard_id is None, ignoring"
        )
    if shard_id is not None and num_shards is None:
        logger.warning(f"Received shard_id={shard_id} but num_shards is None, ignoring")
    
    model_nickname = model_name_or_path
    if "checkpoint" in Path(model_name_or_path).name:
        model_nickname = Path(model_name_or_path).parent.name
    else:
        model_nickname = Path(model_name_or_path).name
    
    output_file = f"{model_nickname}__{dataset_name_or_path.split('/')[-1]}__{split}"
    if shard_id is not None and num_shards is not None:
        output_file += f"__shard-{shard_id}__num_shards-{num_shards}"
    output_file = Path(output_dir, output_file + ".jsonl")
    
    logger.info(f"Will write to {output_file}")
    
    existing_ids = set()
    if os.path.exists(output_file):
        with open(output_file) as f:
            for line in f:
                data = json.loads(line)
                instance_id = data["instance_id"]
                existing_ids.add(instance_id)
    
    logger.info(f"Read {len(existing_ids)} already completed ids from {output_file}")
    
    if Path(dataset_name_or_path).exists():
        dataset = load_from_disk(dataset_name_or_path)
    else:
        dataset = load_dataset(dataset_name_or_path)
    
    if split not in dataset:
        raise ValueError(f"Invalid split {split} for dataset {dataset_name_or_path}")
    
    dataset = dataset[split]
    if "text" not in dataset.column_names:
        logger.warning(
            "Dataset has no 'text' column; building a minimal prompt from problem_statement/hints_text."
        )
        dataset = dataset.map(
            _fallback_text,
            desc="Building fallback text inputs",
            load_from_cache_file=False,
        )
    lens = np.array(list(map(len, dataset["text"])))
    dataset = dataset.select(np.argsort(lens))
    
    if len(existing_ids) > 0:
        dataset = dataset.filter(
            lambda x: x["instance_id"] not in existing_ids,
            desc="Filtering out existing ids",
            load_from_cache_file=False,
        )
    
    if shard_id is not None and num_shards is not None:
        dataset = dataset.shard(num_shards, shard_id, contiguous=True)
    
    inference_args = {
        "test_dataset": dataset,
        "model_name_or_path": model_name_or_path,
        "output_file": output_file,
        "existing_ids": existing_ids,
        "max_cost": max_cost,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    
    if mcp_server_url:
        # Use HTTP-based MCP server
        inference_args["mcp_server_url"] = mcp_server_url
        mcp_inference_simple(**inference_args)
    elif mcp_server_path:
        # Use stdio-based MCP server
        inference_args["mcp_server_path"] = mcp_server_path
        inference_args["mcp_server_args"] = mcp_server_args
        mcp_inference(**inference_args)
    else:
        raise ValueError(
            "Must provide either --mcp_server_path or --mcp_server_url"
        )
    
    logger.info("Done!")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset_name_or_path",
        type=str,
        required=True,
        help="HuggingFace dataset name or local path",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to use",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Model name (e.g., gpt-4, gpt-4-turbo)",
    )
    parser.add_argument(
        "--shard_id",
        type=int,
        default=None,
        help="Shard id to process. If None, process all shards.",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards. If None, process all shards.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        required=True,
        help="Path to the output directory.",
    )
    parser.add_argument(
        "--mcp_server_path",
        type=str,
        default=None,
        help="Path to MCP server executable (for stdio-based MCP)",
    )
    parser.add_argument(
        "--mcp_server_url",
        type=str,
        default=None,
        help="URL of MCP server (for HTTP-based MCP, e.g., http://localhost:8010/mcp)",
    )
    parser.add_argument(
        "--mcp_server_args",
        type=str,
        default="",
        help="Arguments for MCP server (space-separated)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--max_cost",
        type=float,
        default=None,
        help="Maximum cost to spend on inference (not used for MCP, kept for compatibility)",
    )
    args = parser.parse_args()
    main(**vars(args))
