# Running SWE-bench with ChatGPT via MCP

This guide explains how to run SWE-bench evaluations using ChatGPT through MCP (Model Context Protocol).

## Overview

MCP (Model Context Protocol) allows you to connect ChatGPT to external tools and data sources. This integration enables you to use ChatGPT for SWE-bench inference while leveraging MCP's capabilities.

## Prerequisites

1. **Install SWE-bench with dependencies:**
   ```bash
   pip install -e ".[datasets]"
   ```

2. **Install MCP client library (if using stdio-based MCP):**
   ```bash
   pip install mcp
   ```

3. **Set up OpenAI API key:**
   ```bash
   export OPENAI_API_KEY=your_api_key_here
   ```

## Option 1: Using Direct OpenAI API (Recommended)

The simplest approach is to use the existing `run_api.py` script, which directly calls the OpenAI API:

```bash
python -m swebench.inference.run_api \
    --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
    --split test \
    --model_name_or_path gpt-4 \
    --output_dir ./outputs
```

This works with ChatGPT models (gpt-4, gpt-4-turbo, etc.) and doesn't require MCP setup.

## Option 2: Using MCP Server (Advanced)

If you want to use ChatGPT through an MCP server, you'll need to:

### Step 1: Set up MCP Server

Create or use an existing MCP server that exposes ChatGPT functionality. The server should expose a tool or resource for chat completions.

### Step 2: Configure MCP Server

For HTTP-based MCP servers, you can use the `run_mcp.py` script:

```bash
python -m swebench.inference.run_mcp \
    --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
    --split test \
    --model_name_or_path gpt-4 \
    --output_dir ./outputs \
    --mcp_server_url http://localhost:8010/mcp
```

For stdio-based MCP servers:

```bash
python -m swebench.inference.run_mcp \
    --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
    --split test \
    --model_name_or_path gpt-4 \
    --output_dir ./outputs \
    --mcp_server_path /path/to/mcp-server \
    --mcp_server_args "--arg1 value1"
```

### Step 3: Run Evaluation

After generating predictions, evaluate them:

```bash
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --predictions_path ./outputs \
    --max_workers 8 \
    --run_id my_mcp_evaluation
```

## Option 3: Using ChatGPT Desktop App with MCP

If you're using the ChatGPT desktop app with MCP support:

1. **Configure MCP in ChatGPT settings:**
   - Add your MCP server configuration
   - Ensure the server exposes tools for code completion

2. **Use the MCP integration script:**
   The `run_mcp.py` script can connect to your MCP server and route requests through it.

## Troubleshooting

### MCP Server Not Found

If you get errors about MCP server not being found:
- Ensure the MCP server is running
- Check the server URL/path is correct
- Verify network connectivity for HTTP-based servers

### Import Errors

If you see import errors for MCP:
```bash
pip install mcp
```

### API Key Issues

Make sure your OpenAI API key is set:
```bash
export OPENAI_API_KEY=your_key_here
```

## Example: Complete Workflow

Here's a complete example workflow:

```bash
# 1. Generate predictions using ChatGPT via MCP
python -m swebench.inference.run_mcp \
    --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
    --split test \
    --model_name_or_path gpt-4 \
    --output_dir ./predictions \
    --mcp_server_url http://localhost:8010/mcp \
    --temperature 0.2 \
    --max_tokens 4096

# 2. Evaluate the predictions
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --predictions_path ./predictions \
    --max_workers 4 \
    --run_id gpt4_mcp_run
```

## Notes

- MCP integration is experimental and may require custom MCP server setup
- For most use cases, using `run_api.py` directly is simpler and more reliable
- MCP is useful when you need to integrate with custom tools or workflows
- The output format is compatible with standard SWE-bench evaluation

## Additional Resources

- [SWE-bench Documentation](https://swebench.com/SWE-bench/)
- [MCP Documentation](https://platform.openai.com/docs/mcp)
- [OpenAI API Documentation](https://platform.openai.com/docs/api-reference)
