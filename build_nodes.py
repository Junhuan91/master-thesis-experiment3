#!/usr/bin/env python
# coding: utf-8

import pandas as pd
from llama_index.core.schema import TextNode

# 1. Load Enhanced PHQ-8
df = pd.read_csv("phq8_enhanced_more_info.csv")

nodes = []

# 2. Build Fine-Grained Nodes (one node per pattern/example/indicator)
for _, row in df.iterrows():

    # Shared clinical background text (as a contextual anchor for each node)
    clinical_context = f"""Symptom: {row['symptom_name']} ({row['core_symptom_type']})
Clinical Definition: {row['clinical_definition']}
PHQ-8 Question: {row['question_text']}"""

    shared_metadata = {
        "item_id": int(row["item_id"]),
        "symptom_name": row["symptom_name"],
        "core_type": row["core_symptom_type"],
        "is_core_symptom": row["core_symptom_type"] == "core",
        "is_cognitive": row["core_symptom_type"] == "cognitive",
        "is_somatic": row["core_symptom_type"] == "somatic",
        "is_affective": row["core_symptom_type"] == "affective",
        "is_behavioral": row["core_symptom_type"] == "behavioral",
        "category": "phq8"
    }

    #  Atype：Natural Language Patterns（spoken expression，most important）
    patterns = [p.strip() for p in str(row['natural_language_patterns']).split(';') if p.strip()]
    for pattern in patterns:
        node_text = f"""{clinical_context}

Expression Type: spoken_pattern
Pattern: {pattern}"""
        metadata = {**shared_metadata, "node_type": "spoken_pattern", "source_text": pattern}
        nodes.append(TextNode(text=node_text.strip(), metadata=metadata))

    #  Btype：Functional Impact Examples（outcome of action，help to match indirect expressions）
    impacts = [i.strip() for i in str(row['functional_impact_examples']).split(';') if i.strip()]
    for impact in impacts:
        node_text = f"""{clinical_context}

Expression Type: functional_impact
Impact: {impact}"""
        metadata = {**shared_metadata, "node_type": "functional_impact", "source_text": impact}
        nodes.append(TextNode(text=node_text.strip(), metadata=metadata))

    # --- Ctype：Severity Indicators（severity indicators，help to score）---
    indicators = [s.strip() for s in str(row['severity_indicators']).split(';') if s.strip()]
    for indicator in indicators:
        node_text = f"""{clinical_context}

Expression Type: severity_indicator
Indicator: {indicator}"""
        metadata = {**shared_metadata, "node_type": "severity_indicator", "source_text": indicator}
        nodes.append(TextNode(text=node_text.strip(), metadata=metadata))

    # Dtype:Complete item comprehensive Node (keep one, as a broad semantic fallback)
    full_node_text = f"""Symptom Name: {row['symptom_name']}
Core Type: {row['core_symptom_type']}

Clinical Definition:
{row['clinical_definition']}

PHQ-8 Question:
{row['question_text']}

Natural Language Patterns:
{row['natural_language_patterns']}

Functional Impact Examples:
{row['functional_impact_examples']}

Severity Indicators:
{row['severity_indicators']}

Scoring Rule:
{row['scoring_rule']}"""
    metadata = {**shared_metadata, "node_type": "full_item"}
    nodes.append(TextNode(text=full_node_text.strip(), metadata=metadata))

        # Etype: Denial Patterns (severity 0, reduces false positives)
    if pd.notna(row.get('denial_patterns', '')):
        denials = [d.strip() for d in str(row['denial_patterns']).split(';') if d.strip()]
        for denial in denials:
            node_text = f"""{clinical_context}

Expression Type: denial_pattern
Pattern: {denial}
Severity Implication: 0 (symptom absent)"""
            metadata = {**shared_metadata, "node_type": "denial_pattern", "source_text": denial}
            nodes.append(TextNode(text=node_text.strip(), metadata=metadata))



# 3. Print Summary
print(f"Total Structured PHQ-8 Nodes: {len(nodes)}")
print("\nNode type breakdown:")
from collections import Counter
type_counts = Counter(n.metadata["node_type"] for n in nodes)
for t, c in type_counts.items():
    print(f"  {t}: {c}")

print("\nExample Node (spoken_pattern):")
example = [n for n in nodes if n.metadata["node_type"] == "spoken_pattern"][0]
print("Metadata:", example.metadata)
print("Text Preview:\n", example.text[:300])
