> ### 🔬 AutoEvolve: Sky Lab UC Berkeley Research
> 
> This repository includes **AutoEvolve**, a [Sky Computing Lab, UC Berkeley](https://sky.cs.berkeley.edu/) research extension that builds on top of OpenEvolve. AutoEvolve addresses a key challenge in LLM-driven evolution: when evolution stagnates, the system automatically generates breakthrough ideas using structured problem analysis, then adapts its exploration strategy based on what succeeds and fails.

## Azure OpenAI Support

AutoEvolve supports Azure OpenAI endpoints. The system automatically detects Azure endpoints and uses the appropriate client.

### Configuration

In your `config.yaml`, set the Azure endpoint URL:

```yaml
llm:
  primary_model: "gpt-5"  # Your Azure deployment name
  api_base: "https://YOUR_RESOURCE.openai.azure.com/openai/deployments/YOUR_DEPLOYMENT?api-version=2024-12-01-preview"
  # api_key: Set via OPENAI_API_KEY environment variable or uncomment and set here

database:
  enable_paradigm_breakthrough: true
  paradigm_model: "gpt-5-mini"  # Your Azure deployment name for paradigms
  paradigm_api_base: "https://YOUR_RESOURCE.openai.azure.com/openai/deployments/YOUR_DEPLOYMENT?api-version=2024-12-01-preview"
  # paradigm_api_key: Set via OPENAI_API_KEY environment variable or uncomment and set here
```

**Important:**
- The `api_base` URL must include the full path: `/openai/deployments/DEPLOYMENT_NAME?api-version=VERSION`
- The `primary_model` and `paradigm_model` should match your Azure deployment names
- API keys can be set via environment variables (`OPENAI_API_KEY`) or directly in config
- The system automatically uses `AzureOpenAI` class when Azure endpoints are detected

See `configs/README.md` for more details.
