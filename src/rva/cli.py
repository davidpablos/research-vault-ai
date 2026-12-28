"""Command-line interface (`rva`) uniting all 4 architectural planes (PostgreSQL + pgvector)."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from rva.agent import ResearchAgent, StopConditions
from rva.config import load_config
from rva.doctor import run_doctor
from rva.embeddings import CrossEncoderReranker, build_embedding_provider
from rva.harness import MCPServerConfig, MiniHarness
from rva.index import CorpusIndexer, discover_corpus_files
from rva.ingest import ingest_target, summarize_document
from rva.llm import build_llm_client
from rva.mcp_server import create_mcp_server, run_mcp_server
from rva.organizer import KnowledgeOrganizer, generate_mocs, suggest_taxonomy_clusters
from rva.policy import PolicyEngine
from rva.records import grep_corpus, query_records
from rva.review import acceptance_rate_from_log, interactive_review
from rva.search import HybridSearcher, format_hit_for_llm
from rva.skills import SkillRegistry
from rva.storage import build_store
from rva.study import generate_study_pack
from rva.telemetry import Tracer
from rva.verify import verify_brief
from rva.workflow import run_research_workflow, save_brief_draft

app = typer.Typer(
    name="rva",
    help="research-vault-ai: research agent, PostgreSQL + pgvector hybrid RAG, MCP, and Skills organizer.",
    no_args_is_help=True,
)
eval_app = typer.Typer(help="Living evaluation suite (retrieval, organization, failures).")
app.add_typer(eval_app, name="eval")

console = Console()


def _override_corpus(corpus, database_url: str | None, embed_model: str | None):
    updates = {}
    if database_url:
        updates["database_url"] = database_url
    if embed_model:
        updates["embed_model"] = embed_model
    return replace(corpus, **updates) if updates else corpus


@app.command()
def research(
    question: str = typer.Argument(..., help="Research topic or question"),
    corpus: str = typer.Option("personal", "--corpus", "-c", help="Target corpus profile"),
    mode: Literal["workflow", "agent"] = typer.Option("workflow", "--mode", "-m"),
    topic: str = typer.Option("general", "--topic", "-t"),
    url: list[str] | None = typer.Option(None, "--url", help="Explicit URL(s) for workflow mode"),
    deep_study: bool = typer.Option(
        False,
        "--deep-study",
        help="Also decompose the resulting brief into a multi-note atomic study pack in `_inbox/`",
    ),
    blocks: int = typer.Option(5, "--blocks", help="Target atomic blocks when --deep-study is enabled"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 1: Run safe web research in workflow or autonomous agent mode."""
    cfg = load_config(config_path)
    profile = cfg.get_corpus(corpus)
    profile.ensure_write_structure()
    tracer = Tracer(traces_dir=cfg.traces_dir, mode=mode, pricing=cfg.pricing)
    llm = build_llm_client(cfg.llm, tracer=tracer)
    skills = SkillRegistry(cfg.skills_dir)

    brief_path: Path
    if mode == "workflow":
        res = asyncio.run(
            run_research_workflow(
                question,
                write_root=profile.write_root,
                llm=llm,
                urls=url,
                topic=topic,
                skills=skills,
                tracer=tracer,
                fast_model=cfg.llm.fast_model,
                synthesis_model=cfg.llm.synthesis_model,
            )
        )
        brief_path = res.brief_path
        console.print(f"[green]Brief saved (draft):[/green] {brief_path}")
        console.print(
            f"Citations valid: [bold]{res.verification.validity_pct:.1f}%[/bold] "
            f"({res.verification.valid_citations}/{res.verification.total_citations})"
        )
        if res.errors:
            console.print(f"[yellow]Fetch warnings ({len(res.errors)}):[/yellow] {res.errors}")
    else:
        agent = ResearchAgent(
            llm,
            write_root=profile.write_root,
            skills=skills,
            stop_conditions=StopConditions(),
            tracer=tracer,
            fast_model=cfg.llm.fast_model,
            synthesis_model=cfg.llm.synthesis_model,
        )
        brief, sources, run_res = asyncio.run(agent.research(question, topic=topic))
        verification = verify_brief(
            brief,
            profile.write_root / "sources",
            allowed_urls={s.final_url for s in sources},
        )
        brief_path = save_brief_draft(
            profile.write_root, brief, verification, topic=topic, model_id=cfg.llm.synthesis_model
        )
        console.print(
            f"[green]Agent brief saved (draft):[/green] {brief_path} "
            f"(stopped={run_res.stopped_reason}, steps={run_res.steps_taken})"
        )
        console.print(f"Citations valid: [bold]{verification.validity_pct:.1f}%[/bold]")

    if deep_study:
        pack = asyncio.run(
            generate_study_pack(
                question,
                profile,
                llm,
                topic=topic,
                source_target=str(brief_path),
                num_blocks=blocks,
                skills=skills,
                fast_model=cfg.llm.fast_model,
                synthesis_model=cfg.llm.synthesis_model,
            )
        )
        console.print(
            f"[green]Deep study pack proposed in _inbox/:[/green] "
            f"1 overview + {len(pack.block_proposals)} atomic notes"
        )

    summary = tracer.summarize()
    console.print(f"[dim]{summary.format_line()}[/dim]")


@app.command("study-pack")
def study_pack(
    subject: str = typer.Argument(..., help="Course, book, or technical subject to decompose"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    topic: str = typer.Option("general", "--topic", "-t"),
    doc_type: Literal["math-note", "topic", "runbook", "cheatsheet"] = typer.Option(
        "math-note", "--doc-type"
    ),
    source: str | None = typer.Option(
        None, "--source", "-s", help="Optional PDF, Markdown file, or URL to ground the study pack"
    ),
    blocks: int = typer.Option(5, "--blocks", "-b", help="Number of atomic deep-dive notes (2-8)"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 1+2: Generate 1 overview map + N atomic deep-dive study notes in `_inbox/`."""
    cfg = load_config(config_path)
    profile = cfg.get_corpus(corpus)
    profile.ensure_write_structure()
    tracer = Tracer(traces_dir=cfg.traces_dir, mode="study-pack", pricing=cfg.pricing)
    llm = build_llm_client(cfg.llm, tracer=tracer)
    skills = SkillRegistry(cfg.skills_dir)

    pack = asyncio.run(
        generate_study_pack(
            subject,
            profile,
            llm,
            topic=topic,
            doc_type=doc_type,
            source_target=source,
            num_blocks=blocks,
            skills=skills,
            fast_model=cfg.llm.fast_model,
            synthesis_model=cfg.llm.synthesis_model,
        )
    )
    console.print(f"[green]Overview proposal:[/green] {pack.overview_proposal.inbox_path}")
    for prop in pack.block_proposals:
        slug = Path(prop.metadata.proposal_for).stem
        check = pack.depth_checks.get(slug)
        badge = "[green]DEPTH OK[/green]" if (check and check.passed) else "[yellow]WARN[/yellow]"
        console.print(f"  {badge} {prop.metadata.proposal_for} -> {prop.inbox_path.name}")
    console.print(f"[dim]{tracer.summarize().format_line()}[/dim]")


@app.command()
def ingest(
    target: str = typer.Argument(..., help="Local PDF, Markdown/text file, or URL to import into sources/"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    topic: str = typer.Option("general", "--topic", "-t"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Manually ingest an external PDF, file, or URL into `sources/` (quarantined draft)."""
    cfg = load_config(config_path)
    profile = cfg.get_corpus(corpus)
    out = asyncio.run(ingest_target(target, profile, topic=topic))
    console.print(f"[green]Ingested into quarantine:[/green] {out}")


@app.command()
def summarize(
    target: str = typer.Argument(..., help="Local PDF, Markdown/text file, or URL to analyze"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    topic: str = typer.Option("general", "--topic", "-t"),
    question: str = typer.Option(
        "Extrae las ideas más importantes, conceptos clave y conclusiones prácticas.",
        "--question",
        "-q",
        help="Focus question for idea extraction",
    ),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 1: Ingest a PDF/file/URL and extract cited key ideas into `briefs/` (draft)."""
    cfg = load_config(config_path)
    profile = cfg.get_corpus(corpus)
    profile.ensure_write_structure()
    tracer = Tracer(traces_dir=cfg.traces_dir, mode="summarize", pricing=cfg.pricing)
    llm = build_llm_client(cfg.llm, tracer=tracer)
    skills = SkillRegistry(cfg.skills_dir)

    res = asyncio.run(
        summarize_document(
            target,
            profile,
            llm,
            question=question,
            topic=topic,
            skills=skills,
            tracer=tracer,
            fast_model=cfg.llm.fast_model,
            synthesis_model=cfg.llm.synthesis_model,
        )
    )
    console.print(f"[green]Source saved (draft):[/green] {res.source_path}")
    console.print(f"[green]Brief saved (draft):[/green]  {res.brief_path}")
    if res.injection_suspected:
        console.print("[bold red]Warning: prompt injection pattern detected in source (quarantined).[/bold red]")
    console.print("\n[bold]Resumen ejecutivo:[/bold]")
    console.print(res.brief.executive_summary, markup=False)
    console.print("\n[bold]Ideas clave (citadas):[/bold]")
    for idx, finding in enumerate(res.brief.findings, start=1):
        console.print(f"  {idx}. {finding.claim}", markup=False)
        console.print(
            Text(f'     > "{finding.citation.verbatim_quote}" ({finding.citation.section_heading})', style="dim")
        )
    console.print(
        f"\nCitations valid: [bold]{res.verification.validity_pct:.1f}%[/bold] "
        f"({res.verification.valid_citations}/{res.verification.total_citations})"
    )
    console.print(f"[dim]{tracer.summarize().format_line()}[/dim]")


@app.command()
def index(
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    force_full: bool = typer.Option(False, "--force-full", help="Rebuild corpus index from scratch"),
    database_url: str | None = typer.Option(None, "--database-url"),
    embed_model: str | None = typer.Option(None, "--embed-model"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 3: Incrementally index corpus Markdown files into PostgreSQL + pgvector."""
    cfg = load_config(config_path)
    profile = _override_corpus(cfg.get_corpus(corpus), database_url, embed_model)
    store = build_store(profile)
    try:
        embedder = build_embedding_provider(profile.embed_model, dim=profile.embed_dim)
        indexer = CorpusIndexer(profile, store, embedder)
        stats = indexer.index(force_full=force_full)
        console.print(
            f"[green]Indexed corpus '{stats.corpus}' in PostgreSQL + pgvector:[/green] "
            f"files={stats.total_files}, updated={stats.indexed_files}, "
            f"skipped={stats.skipped_files}, deleted={stats.deleted_files}, "
            f"chunks={stats.total_chunks}, full_reindex={stats.full_reindex}"
        )
    finally:
        store.close()


def _format_score_label(score: float, mode: str, rerank: bool) -> str:
    if rerank:
        return f"rerank {score:.3f}"
    if mode == "hybrid":
        return f"RRF {score:.4f}"
    if mode == "vec":
        return f"coseno {score:.3f}"
    return f"léxico {score:.3f}"


def _clean_chunk_body(text: str, heading_path: str) -> str:
    """Drop redundant leading Markdown heading if already shown in the panel's breadcrumb."""
    lines = text.splitlines()
    last_heading = heading_path.split(">")[-1].strip()
    if lines and lines[0].lstrip().startswith("#"):
        heading_text = lines[0].lstrip("#").strip()
        if heading_text == last_heading:
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines.pop(0)
    return "\n".join(lines).strip() or text.strip()


def _compact_snippet(body: str, *, max_lines: int = 4, max_chars: int = 340) -> tuple[str, bool]:
    """Return a clean multi-line preview so 5 hits scan effortlessly in the terminal."""
    non_empty = [ln.strip() for ln in body.splitlines() if ln.strip()]
    joined = "\n".join(non_empty[:max_lines])
    truncated = len(non_empty) > max_lines
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rstrip() + "…"
        truncated = True
    elif truncated:
        joined += " …"
    return joined, truncated


def _render_hit_panel(rank: int, hit, *, mode: str, rerank: bool, full: bool = False) -> Panel:
    title = (
        f"[bold cyan]#{rank}[/bold cyan] [bold]{hit.rel_path}[/bold] "
        f"[dim](L{hit.start_line}-L{hit.end_line})[/dim]"
    )
    badges = [f"{hit.topic}", f"{hit.doc_type}", _format_score_label(hit.score, mode, rerank)]
    border = "cyan"
    if hit.status == "superseded":
        target = hit.superseded_by or "otra nota"
        badges.append(f"[bold yellow]SUPERSEDED por {target}[/bold yellow]")
        border = "yellow"
    elif hit.status == "deprecated":
        badges.append("[bold yellow]DEPRECATED[/bold yellow]")
        border = "yellow"
    if hit.trust == "untrusted":
        badges.append(f"[dim]origen: {hit.provenance}[/dim]")

    cleaned = _clean_chunk_body(hit.text, hit.heading_path)
    if full:
        body_text = cleaned
        truncated = False
    else:
        body_text, truncated = _compact_snippet(cleaned)

    body_parts = [
        Text(hit.heading_path, style="bold dim"),
        Text(body_text),
    ]
    if truncated:
        body_parts.append(Text("(usa --full para ver el bloque completo)", style="dim italic"))

    return Panel(
        Group(*body_parts),
        title=title,
        title_align="left",
        subtitle=" · ".join(badges),
        subtitle_align="right",
        border_style=border,
        padding=(0, 1),
    )


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    mode: Literal["hybrid", "fts", "vec"] = typer.Option("hybrid", "--mode", "-m"),
    topic: str | None = typer.Option(None, "--topic"),
    doc_type: str | None = typer.Option(None, "--doc-type"),
    include_deprecated: bool = typer.Option(False, "--include-deprecated"),
    rerank: bool = typer.Option(False, "--rerank", help="Apply BAAI/bge-reranker-v2-m3"),
    full: bool = typer.Option(False, "--full", help="Show the complete chunk body instead of a compact preview"),
    raw: bool = typer.Option(
        False,
        "--raw",
        help="Print raw LLM/MCP format including <untrusted_content> tags",
    ),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    database_url: str | None = typer.Option(None, "--database-url"),
    embed_model: str | None = typer.Option(None, "--embed-model"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 3: Search PostgreSQL + pgvector with lexical, vector, or RRF hybrid retrieval."""
    cfg = load_config(config_path)
    profile = _override_corpus(cfg.get_corpus(corpus), database_url, embed_model)
    store = build_store(profile)
    try:
        embedder = build_embedding_provider(profile.embed_model, dim=profile.embed_dim)
        reranker = CrossEncoderReranker() if rerank else None
        searcher = HybridSearcher(profile.name, store, embedder, reranker=reranker)
        hits = searcher.search(
            query,
            mode=mode,
            topic=topic,
            doc_type=doc_type,
            include_deprecated=include_deprecated,
            use_reranker=rerank,
            top_k=top_k,
        )
        if not hits:
            console.print("[yellow]No results found.[/yellow]")
            return
        if raw:
            for hit in hits:
                console.print(format_hit_for_llm(hit), markup=False)
                console.print("-" * 60)
            return
        for rank, hit in enumerate(hits, start=1):
            console.print(_render_hit_panel(rank, hit, mode=mode, rerank=rerank, full=full))
    finally:
        store.close()


@app.command()
def query(
    doc_type: str = typer.Argument(..., help="incident | rfc | adr | initiative | topic"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    filter_json: str = typer.Option("{}", "--filters", help='JSON object e.g. \'{"severity":"high"}\''),
    date_from: str | None = typer.Option(None, "--from"),
    date_to: str | None = typer.Option(None, "--to"),
    group_by: str | None = typer.Option(None, "--group-by"),
    limit: int = typer.Option(50, "--limit"),
    database_url: str | None = typer.Option(None, "--database-url"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 3: Run structured, allowlist-validated queries over PostgreSQL JSONB fields."""
    cfg = load_config(config_path)
    profile = _override_corpus(cfg.get_corpus(corpus), database_url, None)
    store = build_store(profile)
    try:
        rows = query_records(
            store,
            profile.name,
            doc_type,
            filters=json.loads(filter_json),
            date_from=date_from,
            date_to=date_to,
            group_by=group_by,
            limit=limit,
        )
        console.print_json(json.dumps(rows, ensure_ascii=False))
    finally:
        store.close()


@app.command()
def grep(
    pattern: str = typer.Argument(..., help="Literal or regex pattern"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    path_glob: str | None = typer.Option(None, "--glob"),
    max_results: int = typer.Option(30, "--max-results"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 3: Search corpus files directly with ripgrep/regex."""
    cfg = load_config(config_path)
    profile = cfg.get_corpus(corpus)
    matches = grep_corpus(profile, pattern, path_glob=path_glob, max_results=max_results)
    for m in matches:
        console.print(f"[cyan]{m.rel_path}:{m.line_number}[/cyan] {m.line}")


@app.command()
def mcp(
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    toolset: Literal["read", "organizer", "all"] = typer.Option("read", "--toolset"),
    transport: Literal["stdio", "streamable-http"] = typer.Option("stdio", "--transport"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8765, "--port"),
    database_url: str | None = typer.Option(None, "--database-url"),
    embed_model: str | None = typer.Option(None, "--embed-model"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 3: Run the MCP server (`stdio` or authenticated loopback `streamable-http`)."""
    cfg = load_config(config_path)
    profile = _override_corpus(cfg.get_corpus(corpus), database_url, embed_model)
    store = build_store(profile)
    embedder = build_embedding_provider(profile.embed_model, dim=profile.embed_dim)
    server = create_mcp_server(profile, store, embedder, toolset=toolset)
    try:
        run_mcp_server(server, transport=transport, host=host, port=port)
    finally:
        store.close()


@app.command()
def organize(
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    mocs: bool = typer.Option(True, "--mocs/--no-mocs", help="Regenerate deterministic MOCs"),
    dedup: bool = typer.Option(True, "--dedup/--no-dedup", help="Run 3-tier duplicate detection"),
    cluster: int = typer.Option(0, "--cluster", help="If >0, suggest k topic clusters via k-means"),
    consolidate: str | None = typer.Option(None, "--consolidate", help="Consolidate one rel_path via LLM"),
    database_url: str | None = typer.Option(None, "--database-url"),
    embed_model: str | None = typer.Option(None, "--embed-model"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 2: Run MOC regeneration, 3-tier deduplication, clustering, or LLM consolidation."""
    cfg = load_config(config_path)
    profile = _override_corpus(cfg.get_corpus(corpus), database_url, embed_model)
    store = build_store(profile)
    try:
        embedder = build_embedding_provider(profile.embed_model, dim=profile.embed_dim)
        if mocs:
            paths = generate_mocs(profile, store)
            console.print(f"[green]Generated {len(paths)} MOC(s) in {profile.write_root / 'mocs'}[/green]")

        if dedup:
            docs_text = {
                rel: abs_p.read_text(encoding="utf-8", errors="replace")
                for _, abs_p, rel in discover_corpus_files(profile)
            }
            org = KnowledgeOrganizer(profile, store, embedder)
            dups = org.propose_duplicates(docs_text)
            console.print(f"[cyan]Duplicate proposals written to _inbox/:[/cyan] {len(dups)}")

        if cluster > 0:
            vecs = store.get_document_embeddings(profile.name, status="active")
            clusters = suggest_taxonomy_clusters(vecs, k=cluster)
            console.print_json(json.dumps({str(k): v for k, v in clusters.items()}, ensure_ascii=False))

        if consolidate:
            import frontmatter as fm_lib

            tracer = Tracer(traces_dir=cfg.traces_dir, mode="organize", pricing=cfg.pricing)
            llm = build_llm_client(cfg.llm, tracer=tracer)
            skills = SkillRegistry(cfg.skills_dir)
            org = KnowledgeOrganizer(profile, store, embedder, llm=llm, skills=skills)
            target = (profile.write_root / consolidate).resolve()
            post = fm_lib.load(target)
            prop = org.consolidate_document(
                consolidate,
                str(post.metadata.get("title") or target.stem),
                post.content,
                topic=str(post.metadata.get("topic") or "general"),
            )
            if prop:
                console.print(f"[green]Consolidation proposal created:[/green] {prop.inbox_path}")
            else:
                console.print("[dim]Organizer decided: keep_as_source (no proposal created).[/dim]")
    finally:
        store.close()


@app.command()
def review(
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    stats: bool = typer.Option(False, "--stats", help="Show acceptance-rate stats from _inbox/_log.jsonl"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 2: Human-in-the-loop review of `_inbox/` proposals with color diffs."""
    cfg = load_config(config_path)
    profile = cfg.get_corpus(corpus)
    if stats:
        console.print_json(json.dumps(acceptance_rate_from_log(profile), ensure_ascii=False))
        return
    interactive_review(profile, console=console)


@app.command()
def doctor(
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    database_url: str | None = typer.Option(None, "--database-url"),
    embed_model: str | None = typer.Option(None, "--embed-model"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 2: Audit corpus health and write `mocs/_salud.md`."""
    cfg = load_config(config_path)
    profile = _override_corpus(cfg.get_corpus(corpus), database_url, embed_model)
    store = build_store(profile)
    try:
        embedder = build_embedding_provider(profile.embed_model, dim=profile.embed_dim)
        report, path = run_doctor(profile, store=store, embedder=embedder)
        table = Table(title=f"Corpus Health: {report.corpus}")
        table.add_column("Check")
        table.add_column("Issues", justify="right")
        table.add_row("Broken wikilinks", str(len(report.broken_wikilinks)))
        table.add_row("Orphan notes", str(len(report.orphan_notes)))
        table.add_row("Invalid frontmatter", str(len(report.invalid_frontmatter)))
        table.add_row("Dangling superseded_by", str(len(report.dangling_superseded_by)))
        table.add_row("Stale active notes", str(len(report.stale_notes)))
        table.add_row("Stale _inbox/ proposals (>14d)", str(len(report.stale_inbox_proposals)))
        table.add_row("Index metadata mismatches", str(len(report.index_mismatch)))
        console.print(table)
        if path:
            console.print(f"[green]Health report written to:[/green] {path}")
    finally:
        store.close()


@app.command()
def chat(
    prompt: str = typer.Argument(..., help="User prompt for the Phase 4 Mini-Harness"),
    corpus: str = typer.Option("personal", "--corpus", "-c"),
    policy_path: Path = typer.Option(Path("policy.toml"), "--policy"),
    database_url: str | None = typer.Option(None, "--database-url"),
    config_path: Path | None = typer.Option(None, "--config"),
) -> None:
    """Plane 4: Run the Mini-Harness connected to local rva MCP server(s) with Skills & Policy."""
    cfg = load_config(config_path)
    tracer = Tracer(traces_dir=cfg.traces_dir, mode="harness", pricing=cfg.pricing)
    llm = build_llm_client(cfg.llm, tracer=tracer)
    skills = SkillRegistry(cfg.skills_dir)
    policy_file = policy_path if policy_path.exists() else Path("policy.toml.example")
    policy = PolicyEngine.from_toml(policy_file)

    async def _approve(server: str, tool: str, args: dict, note: str) -> bool:
        ans = console.input(
            f"[yellow]Approve {server}.{tool}({json.dumps(args)})?[/yellow] [{note}] (y/N): "
        )
        return ans.strip().lower() in ("y", "yes", "s", "si")

    async def _run() -> None:
        mcp_args = ["-m", "rva.cli", "mcp", "--corpus", corpus, "--toolset", "read"]
        if database_url:
            mcp_args.extend(["--database-url", database_url])
        async with MiniHarness(
            llm, skills=skills, policy=policy, tracer=tracer, approval_cb=_approve
        ) as harness:
            await harness.connect_server(
                MCPServerConfig(name="rva-read", command=sys.executable, args=mcp_args)
            )
            res = await harness.run(prompt)
            console.print(res.final_text, markup=False)

    asyncio.run(_run())
    console.print(f"[dim]{tracer.summarize().format_line()}[/dim]")


@eval_app.command("add-failure")
def eval_add_failure(
    query_text: str = typer.Argument(..., help="Real query that failed in production"),
    expected: list[str] = typer.Option(..., "--expected", "-e", help="Expected `rel_path#Heading`"),
    kind: Literal["exact", "concept", "crosslingual", "structured", "no_answer"] = typer.Option(
        "concept", "--kind"
    ),
    lang: str = typer.Option("es", "--lang"),
    dataset: Path = typer.Option(Path("evals/retrieval.jsonl"), "--dataset"),
) -> None:
    """Append a real retrieval failure to the living eval dataset (`evals/retrieval.jsonl`)."""
    dataset.parent.mkdir(parents=True, exist_ok=True)
    existing_count = (
        sum(1 for ln in dataset.read_text(encoding="utf-8").splitlines() if ln.strip())
        if dataset.is_file()
        else 0
    )
    entry = {
        "id": f"r-{existing_count + 1:03d}",
        "query": query_text,
        "lang": lang,
        "expected": expected,
        "kind": kind,
        "origin": "failure",
        "added": datetime.now(UTC).date().isoformat(),
    }
    with dataset.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    console.print(f"[green]Added living eval case {entry['id']} to {dataset}[/green]")


if __name__ == "__main__":
    app()
