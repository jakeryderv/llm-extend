import click
import llm
from click_default_group import DefaultGroup
from llm_extend.core import Context, Pipeline, load_config
from llm_extend.storage import Storage
from llm_extend.middleware.history import HistoryMiddleware


def _load_conversation(model, db):
    """Load most recent conversation from DB, or return None."""
    if "conversations" not in db.table_names():
        return None
    rows = list(db["conversations"].rows_where(order_by="id desc", limit=1))
    if not rows:
        return None
    conversation = model.conversation()
    for resp_row in db["responses"].rows_where("conversation_id = ?", [rows[0]["id"]]):
        conversation.responses.append(llm.Response.from_row(db, resp_row))
    return conversation


# ============================================================
# Main group
# ============================================================


@click.group(cls=DefaultGroup, default="ask", default_if_no_args=False)
@click.pass_context
def main(ctx):
    """LLM with smart context management. Ephemeral by default."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config()
    ctx.obj["storage"] = Storage(ctx.obj["config"])


def get_pipeline(ctx) -> Pipeline:
    """Build pipeline with registered middleware"""
    config = ctx.obj["config"]
    storage = ctx.obj["storage"]

    pipeline = Pipeline(config)
    pipeline.register(HistoryMiddleware(config, storage))
    # future middleware registered here
    return pipeline


# ============================================================
# Default command: ask
# ============================================================


@main.command()
@click.argument("prompt")
@click.option("-h", "--history", is_flag=True, help="Include relevant history")
@click.option("-s", "--session", is_flag=True, help="Continue current session")
@click.option("-m", "--model", default=None, help="Model to use")
@click.option("--no-history", is_flag=True, help="Force ephemeral mode")
@click.pass_context
def ask(ctx, prompt, history, session, model, no_history):
    """Send a prompt to the LLM"""
    flags = set()
    if history and not no_history:
        flags.add("history")
    if session:
        flags.add("session")
        if not no_history:
            flags.add("history")

    context = Context(raw_input=prompt, flags=flags, config=ctx.obj["config"])
    context = get_pipeline(ctx).run(context)

    # Feature 4: default model from config
    if not model:
        model = ctx.obj["config"].get("llm", {}).get("default_model")

    llm_model = llm.get_model(model)

    storage = ctx.obj["storage"]

    if session:
        conversation = _load_conversation(llm_model, storage.db)
        if conversation is None:
            conversation = llm_model.conversation()
        response = conversation.prompt(context.prompt)
    else:
        response = llm_model.prompt(context.prompt)

    # Feature 1: streaming output
    chunks = []
    for chunk in response:
        click.echo(chunk, nl=False)
        chunks.append(chunk)
    click.echo()  # trailing newline

    # Feature 2: auto-log after each prompt
    storage.log_response(response)


# ============================================================
# History commands
# ============================================================


@main.group()
@click.pass_context
def history(ctx):
    """Manage conversation history"""
    pass


@history.command(name="search")
@click.argument("query")
@click.option("-k", default=5, help="Number of results")
@click.pass_context
def history_search(ctx, query, k):
    """Search conversation history semantically"""
    storage = ctx.obj["storage"]
    results = storage.search_similar(query, k)

    for r in results:
        click.echo(f"---\n{r['prompt']}\n→ {r['response'][:200]}...\n")


@history.command(name="recent")
@click.option("-n", default=10, help="Number of results")
@click.pass_context
def history_recent(ctx, n):
    """Show recent conversations"""
    storage = ctx.obj["storage"]
    results = storage.get_recent(n)

    for r in results:
        click.echo(f"---\n{r['prompt']}\n→ {r['response'][:200]}...\n")


@history.command(name="embed")
@click.pass_context
def history_embed(ctx):
    """Backfill embeddings for existing conversations"""
    storage = ctx.obj["storage"]
    count = storage.embed_missing()
    click.echo(f"Embedded {count} conversations")


# ============================================================
# Config commands (placeholder)
# ============================================================


@main.group()
@click.pass_context
def config(ctx):
    """Manage configuration"""
    pass


@config.command(name="show")
@click.pass_context
def config_show(ctx):
    """Show current configuration"""
    import json

    click.echo(json.dumps(ctx.obj["config"], indent=2))


# ============================================================
# Future: RAG commands
# ============================================================

# @main.group()
# def rag():
#     """Manage RAG sources"""
#     pass
#
# @rag.command(name="add")
# @click.argument("path")
# def rag_add(path):
#     """Add a RAG source"""
#     pass
#
# @rag.command(name="list")
# def rag_list():
#     """List RAG sources"""
#     pass


# ============================================================
# Future: MCP commands
# ============================================================

# @main.group()
# def mcp():
#     """Manage MCP servers"""
#     pass


if __name__ == "__main__":
    main()
