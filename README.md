# Bedrock Agent CLI

A minimal command-line application for running agentic workflows using AWS Bedrock models with LangChain.

## Installation

### From source

```bash
# Clone the repository
git clone https://github.com/rcogill/bedrock_agent.git
cd bedrock_agent

# Create a new virtual environment
python -m venv .env
source .venv/bin/activate

# Install with pip
pip install -e .
```

## AWS Credentials Setup

The application uses AWS credentials to access Bedrock. Configure your credentials using one of these methods:

### Option 1: AWS Credentials File (Recommended)

Create or edit `~/.aws/credentials`:

```ini
[default]
aws_access_key_id = YOUR_ACCESS_KEY
aws_secret_access_key = YOUR_SECRET_KEY
```

And `~/.aws/config`:

```ini
[default]
region = us-east-1
```

### Option 2: Environment Variables

```bash
export AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
export AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
export AWS_DEFAULT_REGION=us-east-1
```

### Option 3: Configuration File

Add credentials directly in your agent configuration file (not recommended for production):

```yaml
aws:
  access_key_id: YOUR_ACCESS_KEY
  secret_access_key: YOUR_SECRET_KEY
  region: us-east-1
```

## Usage

### Basic Usage

Run with the default coding agent:

```bash
bedrock-agent
```

### With Custom Configuration

```bash
# Run the coding agent
bedrock-agent --config config/coding_agent.yaml

# Run the research agent
bedrock-agent --config config/research_agent.yaml

# Run the coding agent with Amazon Ergo
bedrock-agent --config config/coding_agent_ergo.yaml
```

### Interactive Commands

Once the application is running, you can:

- Type any message to interact with the agent
- `/save <filename>` - Save conversation history to a JSON file
- `/load <filename>` - Load a previously saved conversation
- `/clear` - Clear the current conversation history
- `/help` - Show available commands
- `/exit` or `/quit` - Exit the application

## Available Agents

### Coding Agent (`config/coding_agent.yaml`)

A coding assistant with filesystem access for exploring and modifying code.

**Tools:**
- `list_directory` - List contents of a directory
- `read_file` - Read contents of a file
- `write_file` - Write content to a file
- `create_directory` - Create a new directory

### Research Agent (`config/research_agent.yaml`)

A research assistant that can search the web and analyze documents.

**Tools:**
- `web_search` - Search the web using DuckDuckGo
- `fetch_webpage` - Fetch and extract text from web pages
- `fetch_pdf` - Download and extract text from PDF documents

## Configuration File Format

```yaml
# Agent configuration
model:
  model_id: "anthropic.claude-3-sonnet-20240229-v1:0"
  temperature: 0.7
  max_tokens: 4096

# AWS configuration (optional - uses default credentials if not specified)
aws:
  region: us-east-1
  # access_key_id: YOUR_KEY  # Optional
  # secret_access_key: YOUR_SECRET  # Optional

# System prompt for the agent
system_prompt: |
  You are a helpful assistant...

# Tools to enable (pick from available tools)
tools:
  - list_directory
  - read_file
  - write_file
  - create_directory
  - web_search
  - fetch_webpage
  - fetch_pdf

cache_enabled: true
```

## Available Tools

### Filesystem Tools

| Tool | Description |
|------|-------------|
| `list_directory` | List contents of a directory |
| `read_file` | Read contents of a file (max 1MB) |
| `write_file` | Write content to a file |
| `create_directory` | Create a new directory |

### Research Tools

| Tool | Description |
|------|-------------|
| `web_search` | Search the web via DuckDuckGo (returns up to 10 results) |
| `fetch_webpage` | Fetch a webpage and convert to plain text |
| `fetch_pdf` | Fetch a PDF and extract text content (max 50MB) |

## Example Sessions

### Coding Agent

```
$ bedrock-agent --config config/coding_agent.yaml

Bedrock Agent CLI
Model: us.anthropic.claude-opus-4-5-20251101-v1:0
Tools: list_directory, read_file, write_file, create_directory
Type /help for available commands, /exit to quit.

You: List the files in the current directory

Agent: I'll list the contents of the current directory for you.

[Tool: list_directory(path=".")]
  Contents of '.': - README.md (file)...

The current directory contains:
- **README.md** - Project documentation
- **pyproject.toml** - Python project configuration
- **src/** - Source code directory
- **config/** - Configuration files

You: /exit
Goodbye!
```

### Research Agent

```
$ bedrock-agent --config config/research_agent.yaml

Bedrock Agent CLI
Model: us.anthropic.claude-opus-4-5-20251101-v1:0
Tools: web_search, fetch_webpage, fetch_pdf
Type /help for available commands, /exit to quit.

You: What are the latest developments in quantum computing?

Agent: I'll search for recent developments in quantum computing.

[Tool: web_search(query="quantum computing latest developments 2024")]
  Search results for 'quantum computing latest developments 2024'...

[Tool: fetch_webpage(url="https://example.com/quantum-news")]
  Content from 'https://example.com/quantum-news'...

Based on my research, here are the key recent developments in quantum computing:

1. **Error Correction Advances**: ...
2. **New Qubit Technologies**: ...
3. **Research Highlights**: ...

Sources:
- https://example.com/quantum-news
- https://example.com/quantum-research

You: /exit
Goodbye!
```

## Prompt Caching

Prompt caching can be optionally used to reduce costs for long-running tasks. Caching is supported in the agent configuration through the use of two parameters:
- `cache_enabled` (default: `false`) - Enables explicit prompt caching for the agent.
- `cache_tokens` (default: 10000) - Interval for moving message-level cache points.

The caching request format is selected automatically based on the model family:

| Model family | Caching strategy | Meaning of `cache_tokens` |
|--------------|------------------|---------------------------|
| Anthropic Claude | Moves a checkpoint through the conversation messages | Number of new input tokens between checkpoint updates |
| Amazon Ergo | Fixed checkpoints in the system prompt and tool definitions | Not used; Ergo does not support message-level checkpoints |
| Other or unknown | No explicit cache controls are sent | Ignored |

For Ergo, the checkpoints are installed on every request and do not move. Ergo requires a cumulative prefix of at least 1,024 tokens for a checkpoint to create a cache entry, supports up to four checkpoints, and has a 30-minute cache TTL. Even when a checkpoint is correctly formatted, inference succeeds without caching if the prefix is below the minimum.

### Tests

Run the offline caching tests with:

```bash
pytest
```

## Creating Custom Agents

You can create your own agent configurations by:

1. Creating a new YAML file in the `config/` directory
2. Specifying the model, system prompt, and tools, and prompt caching options
3. Running with `bedrock-agent --config config/your_agent.yaml`

Mix and match tools from both filesystem and research categories to create specialized agents for your use case.

## License

MIT