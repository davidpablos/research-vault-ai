"""Tests for deep atomic study-pack generation, pedagogical depth validator, and math catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import frontmatter

from rva.catalog import EntityCatalog
from rva.config import CorpusProfile
from rva.llm import LLMResponse
from rva.schemas import StudyBlockPlan, StudySeriesPlan
from rva.skills import SkillRegistry
from rva.study import generate_study_pack, validate_study_note_depth

_DEEP_NOTE_BODY = """# Bloque de prueba

## Intuición geométrica / conceptual
Un vector en $\\mathbb{R}^2$ representa tanto un desplazamiento como un punto anclado en el origen.
Visualizar la base estándar permite entender las coordenadas como factores de escala sobre $\\hat{\\imath}$ y $\\hat{\\jmath}$.

## Desarrollo formal y derivación
Dado un conjunto $\\{\\vec{v}_1, \\dots, \\vec{v}_k\\} \\subset \\mathbb{R}^n$, su combinación lineal es:

$$
\\vec{w} = \\sum_{i=1}^{k} c_i \\vec{v}_i
$$

El conjunto es linealmente independiente si la única solución de $\\sum c_i \\vec{v}_i = \\vec{0}$ es la trivial $c_i = 0$.

## Ejemplo numérico resuelto paso a paso
Comprobemos si $\\vec{v}_1 = (1, 2)$ y $\\vec{v}_2 = (3, 1)$ forman una base de $\\mathbb{R}^2$:
1. Planteamos $c_1(1, 2) + c_2(3, 1) = (0, 0)$.
2. De $2c_1 + c_2 = 0$ despejamos $c_2 = -2c_1$ y sustituimos en $c_1 + 3(-2c_1) = -5c_1 = 0 \\implies c_1 = c_2 = 0$.
3. Como son 2 vectores independientes en $\\mathbb{R}^2$, generan todo el plano y forman base.

## Errores frecuentes y matices
Confundir el vector geométrico (independiente del sistema de coordenadas) con la tupla de coordenadas que depende de la base elegida.

## Conexión práctica
Cada chunk indexado en `pgvector` es un vector en $\\mathbb{R}^{384}$ sobre una base latente aprendida.

## Ejercicios de autoevaluación
1. Expresa $(7, 4)$ como combinación lineal de $(1, 2)$ y $(3, 1)$.

> [!faq]- Solución Ejercicio 1
> Resolviendo $c_1 + 3c_2 = 7$ y $2c_1 + c_2 = 4$ se obtiene $c_1 = 1, c_2 = 2$.

2. Indica si $(2, 4)$ y $(-1, -2)$ son linealmente independientes.

> [!faq]- Solución Ejercicio 2
> No: $(2, 4) = -2(-1, -2)$, por lo que su span es una recta.

## Enlaces relacionados
- [[topics/algebra-lineal/00-mapa-algebra-lineal|Mapa]]
"""


class _FakeStudyLLM:
    def generate_structured(self, *, schema, **kwargs: Any):
        assert schema is StudySeriesPlan
        plan = StudySeriesPlan(
            series_title="Esencia del Álgebra Lineal",
            topic="álgebra lineal",  # intentionally accented alias to test catalog normalization!
            doc_type="math-note",
            overview_summary="Mapa completo de la serie de 3Blue1Brown dividido en bloques atómicos.",
            blocks=[
                StudyBlockPlan(
                    slug="01-vectores-span-y-bases",
                    title="Vectores, Span y Bases",
                    scope="Capítulos 1-2",
                    key_concepts=["vector", "combinación lineal", "span", "base"],
                    prerequisites=[],
                ),
                StudyBlockPlan(
                    slug="02-transformaciones-y-matrices",
                    title="Transformaciones Lineales y Matrices",
                    scope="Capítulos 3-5",
                    key_concepts=["matriz", "composición", "transformación lineal"],
                    prerequisites=["01-vectores-span-y-bases"],
                ),
            ],
        )
        return plan, LLMResponse(text="{}", model="fake-llm")

    def generate_text(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(text=_DEEP_NOTE_BODY, model="fake-llm")


def test_depth_validator_rejects_shallow_and_accepts_deep() -> None:
    shallow = validate_study_note_depth("# Algebra\n- Vectores son flechas.\n- Matrices transforman.")
    assert shallow.passed is False
    assert "worked_example" in shallow.missing
    assert "foldable_solution" in shallow.missing

    deep = validate_study_note_depth(_DEEP_NOTE_BODY)
    assert deep.passed is True
    assert deep.missing == []


def test_personal_math_catalog_normalizes_aliases() -> None:
    cat = EntityCatalog.from_yaml("catalog/personal.yaml")
    assert cat.normalize("álgebra lineal") == "algebra-lineal"
    assert cat.normalize("Linear Algebra") == "algebra-lineal"
    assert cat.normalize("cálculo") == "analisis-real"
    assert cat.normalize("estadística") == "probabilidad-estadistica"


async def test_generate_study_pack_creates_overview_and_atomic_proposals(tmp_path: Path) -> None:
    corpus = CorpusProfile(
        name="personal",
        write_root=tmp_path / "vault",
        read_roots=(),
        state_dir=tmp_path / "state",
        catalog_path=Path("catalog/personal.yaml").resolve(),
    )
    skills = SkillRegistry("skills")
    assert any(s.name == "deep-study-series" for s in skills.list_summaries())

    pack = await generate_study_pack(
        "Essence of Linear Algebra (3Blue1Brown)",
        corpus,
        _FakeStudyLLM(),
        topic="Álgebra Lineal",
        doc_type="math-note",
        num_blocks=2,
        skills=skills,
    )
    # Topic normalized via catalog/personal.yaml
    assert pack.plan.topic == "algebra-lineal"
    assert pack.overview_proposal.inbox_path.is_file()
    assert len(pack.block_proposals) == 2
    assert all(chk.passed for chk in pack.depth_checks.values())

    # Every proposal sits in _inbox/ as draft + reviewed=false with canonical topic
    for prop in [pack.overview_proposal, *pack.block_proposals]:
        post = frontmatter.load(prop.inbox_path)
        assert post.metadata["status"] == "draft"
        assert post.metadata["reviewed"] is False
        assert post.metadata["topic"] == "algebra-lineal"
