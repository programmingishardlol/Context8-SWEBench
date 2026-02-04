# Quick Start: Running SWE-bench with ChatGPT via MCP

This guide provides a quick way to run SWE-bench evaluations using ChatGPT through MCP (Model Context Protocol).

## Prerequisites

1. **Install SWE-bench:**
   ```bash
   git clone https://github.com/princeton-nlp/SWE-bench.git
   cd SWE-bench
   pip install -e .
   ```

2. **Install inference dependencies:**
   ```bash
   pip install -e ".[datasets]"
   ```

3. **Set up OpenAI API key:**
   ```bash
   export OPENAI_API_KEY=your_api_key_here
   ```

## Option 1: Direct API (Simplest - Recommended)

The easiest way is to use the existing API script directly:

```bash
# Generate predictions
python -m swebench.inference.run_api \
    --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
    --split test \
    --model_name_or_path gpt-4 \
    --output_dir ./predictions

# Evaluate predictions
python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --predictions_path ./predictions \
    --max_workers 4 \
    --run_id gpt4_evaluation
```

## Option 2: Using MCP Server

If you have an MCP server set up:

1. **Install MCP dependencies:**
   ```bash
   pip install -e ".[mcp]"
   # or
   pip install mcp requests
   ```

2. **Start your MCP server** (if using HTTP-based):
   ```bash
   # Your MCP server should be running at, e.g., http://localhost:8010/mcp
   ```

3. **Run inference via MCP:**
   ```bash
   # For HTTP-based MCP server
   python -m swebench.inference.run_mcp \
       --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
       --split test \
       --model_name_or_path gpt-4 \
       --output_dir ./predictions \
       --mcp_server_url http://localhost:8010/mcp

   # For stdio-based MCP server
   python -m swebench.inference.run_mcp \
       --dataset_name_or_path princeton-nlp/SWE-bench_Lite \
       --split test \
       --model_name_or_path gpt-4 \
       --output_dir ./predictions \
       --mcp_server_path /path/to/mcp-server
   ```

4. **Evaluate:**
   ```bash
   python -m swebench.harness.run_evaluation \
       --dataset_name princeton-nlp/SWE-bench_Lite \
       --predictions_path ./predictions \
       --max_workers 4 \
       --run_id gpt4_mcp_evaluation
   ```

## What is MCP?

MCP (Model Context Protocol) is a protocol that allows AI assistants like ChatGPT to connect to external tools and data sources. Using MCP with SWE-bench allows you to:

- Integrate with custom tools and workflows
- Use ChatGPT through MCP servers
- Leverage MCP's tool ecosystem

## Troubleshooting

### "MCP library not available"
```bash
pip install mcp
```

### "MCP server not found"
- Ensure your MCP server is running
- Check the server URL/path is correct
- For HTTP servers, verify network connectivity

### "OpenAI API key not found"
```bash
export OPENAI_API_KEY=your_key_here
```

## Next Steps

- See [MCP Integration Guide](docs/guides/mcp_integration.md) for detailed documentation
- See [Evaluation Guide](docs/guides/evaluation.md) for evaluation options
- See [Quick Start Guide](docs/guides/quickstart.md) for general SWE-bench usage

## Example Script

See `examples/run_swebench_with_chatgpt_mcp.sh` for a complete example script.
