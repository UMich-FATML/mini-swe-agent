# Python bindings

!!! abstract "Overview"

    This page shows the most basic example of how to use mini-SWE-agent as a Python library.
    For more advanced usage, subclassing, and mix & match of components, see [subclassing and more](../advanced/cookbook.md).

## Hello world

```python
import logging

from minisweagent.agents.default import DefaultAgent
from minisweagent.models import get_model
from minisweagent.environments.local import LocalEnvironment

logging.basicConfig(level=logging.DEBUG)
task = "Write a hello world program"
model_name = "anthropic/claude-sonnet-4-5-20250929"

agent = DefaultAgent(
    get_model(input_model_name=model_name),
    LocalEnvironment(),
)

# Run the agent
agent.run(task)
```

## Resume an incomplete trajectory

`DefaultAgent` can continue an incomplete `mini-swe-agent-1.1` trajectory:

```python
from pathlib import Path

from minisweagent.agents.default import DefaultAgent

resume_agent = DefaultAgent(
    get_model(input_model_name=model_name),
    LocalEnvironment(),
    system_template="",
    instance_template="",
    output_path=Path("resumed.traj.json"),
)
result = resume_agent.resume(Path("previous-run.traj.json"))
```

`resume()` restores the messages, cumulative cost, API-call count, and trailing format-error count. It uses the
current agent's model, environment, configuration, limits, and output path, with a fresh wall-time window. The input
must have an empty `info.exit_status` and no `role: exit` message; completed and otherwise exited trajectories are
rejected. The current model must accept the trajectory's saved message format. Step and cost limits apply to the
restored cumulative totals.

For text-completion models, `resume_agent.resume(path, add_generation_prompt=False)` continues the final rendered
message instead of adding a new assistant generation prompt. This setting applies only to the first resumed model
call. If the trajectory ends with a partial assistant message, the generated content, tool calls, and metadata are
merged into that message so later calls reconstruct the completed assistant turn. Other trajectory endings are not
validated, and the current model and tokenizer must support continuation without a generation prompt.

!!! warning "Execution environment is not restored"

    Trajectories contain conversation state, not filesystem or container state. Preserve the previous environment or
    reconstruct it before resuming. The input trajectory is unchanged unless it is also configured as the agent's
    output path.

{% include-markdown "../_footer.md" %}
