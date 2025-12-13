> ### 🔬 AutoEvolve: Sky Lab UC Berkeley Research
> 
> This repository includes **AutoEvolve**, a [Sky Computing Lab, UC Berkeley](https://sky.cs.berkeley.edu/) research extension that builds on top of OpenEvolve. AutoEvolve addresses a key challenge in LLM-driven evolution: when evolution stagnates, the system automatically generates breakthrough ideas using structured problem analysis, then adapts its exploration strategy based on what succeeds and fails.

## 🚀 Azure OpenAI Support

AutoEvolve supports **Azure OpenAI** with automatic detection. Use this exact config format:

```yaml
# LLM configuration
llm:
  primary_model: "gpt-5"  # Your Azure deployment name
  api_base: "https://east-docetl.openai.azure.com/openai/deployments/gpt-4.1?api-version=2024-12-01-preview"
  api_key: "YOUR_API_KEY_HERE"  # Replace with your Azure API key
  primary_model_weight: 1.0
  temperature: 0.7
  top_p: 0.95
  max_tokens: 32000
  timeout: 600

# Database configuration
database:
  enable_paradigm_breakthrough: true
  stagnation_window: 5
  stagnation_improvement_threshold: 0.01
  paradigm_model: "gpt-5-mini"  # Your Azure deployment name
  paradigm_api_base: "https://east-docetl.openai.azure.com/openai/deployments/gpt-4.1?api-version=2024-12-01-preview"
  paradigm_api_key: "YOUR_API_KEY_HERE"  # Replace with your Azure API key
```

**Just replace `YOUR_API_KEY_HERE` with your actual Azure API key and it will work.**
