#!/bin/bash

# Example script to run SWE-bench with ChatGPT using MCP
# This demonstrates the basic workflow

set -e

# Configuration
DATASET="princeton-nlp/SWE-bench_Lite"
SPLIT="test"
MODEL="gpt-4"
OUTPUT_DIR="./predictions"
MCP_SERVER_URL="http://localhost:8010/mcp"  # Adjust to your MCP server URL

# Step 1: Generate predictions using ChatGPT via MCP
echo "Step 1: Generating predictions with ChatGPT via MCP..."
python -m swebench.inference.run_mcp \
    --dataset_name_or_path "$DATASET" \
    --split "$SPLIT" \
    --model_name_or_path "$MODEL" \
    --output_dir "$OUTPUT_DIR" \
    --mcp_server_url "$MCP_SERVER_URL" \
    --temperature 0.2 \
    --max_tokens 4096

# Alternative: Use direct API (simpler, no MCP needed)
# echo "Step 1: Generating predictions with ChatGPT (direct API)..."
# python -m swebench.inference.run_api \
#     --dataset_name_or_path "$DATASET" \
#     --split "$SPLIT" \
#     --model_name_or_path "$MODEL" \
#     --output_dir "$OUTPUT_DIR"

# Step 2: Evaluate the predictions
echo "Step 2: Evaluating predictions..."
python -m swebench.harness.run_evaluation \
    --dataset_name "$DATASET" \
    --predictions_path "$OUTPUT_DIR" \
    --max_workers 4 \
    --run_id "chatgpt_mcp_evaluation"

echo "Done! Check evaluation_results/ for results."
