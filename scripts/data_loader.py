# Data loading and helper functions for CRIT benchmark
import os
import re
import glob
import json

class Candidate:
    def __init__(self, id, text="", visual_ref=None, neighbors=None):
        self.id = id
        self.text = text
        self.visual_ref = visual_ref
        self.neighbors = neighbors if neighbors is not None else []

class CRITSample:
    def __init__(self, query_id, query_text, candidates, ground_truth_ids):
        self.query_id = query_id
        self.query_text = query_text
        self.candidates = candidates
        self.ground_truth_ids = set(ground_truth_ids)

def get_item_node(item):
    if not isinstance(item, dict):
        return None
    node = item.get("figure") or item.get("image")
    if node and str(node).lower() != "nan":
        return str(node).strip()
    
    # In natural_image benchmark, images are written like "(Image 1)" in the text
    full_str = f"{item.get('subject', '')} {item.get('relation', '')} {item.get('object', '')}"
    m = re.search(r"\(Image\s*(\d+)\)", full_str, re.IGNORECASE)
    if m:
        return f"Image {m.group(1)}"
    return None

def normalize_crit_record(data):
    # Get query id and question text
    qid = str(data.get("id") or data.get("query_id") or "q_0")
    qtext = str(data.get("question") or data.get("query") or "")
    
    candidates = {}
    subgraph = data.get("subgraph") or []

    # If it is the standard CRIT benchmark format
    if "image_labels" in data and data["image_labels"]:
        # Mapping to handle lowercase and uppercase figure names (e.g. 'image 1' vs 'Image 1')
        label_map = {}
        for lbl in data["image_labels"]:
            label_map[str(lbl).lower().strip()] = str(lbl)

        fig_nodes = []
        direct_facts = {}
        direct_entities = {}
        extra_triples = []

        for item in subgraph:
            if not isinstance(item, dict):
                continue
            node = get_item_node(item)
            subj = str(item.get("subject", "")).strip()
            obj = str(item.get("object", "")).strip()
            rel = str(item.get("relation", "")).strip()
            fact_text = f"{subj} {rel} {obj}".strip()
            
            node_key = str(node).lower() if node else ""
            if node_key in label_map:
                real_label = label_map[node_key]
                fig_nodes.append(real_label)
                if real_label not in direct_facts:
                    direct_facts[real_label] = []
                    direct_entities[real_label] = set()
                direct_facts[real_label].append(fact_text)
                direct_entities[real_label].add(subj.lower())
                direct_entities[real_label].add(obj.lower())
            else:
                # Triples with no direct figure label (intermediate reasoning hops)
                extra_triples.append((subj, obj, fact_text))

        # Connect intermediate reasoning hops to candidates that share entity keywords
        bridged_facts = {}
        candidate_entities = {}
        for lbl in data["image_labels"]:
            ents = set(direct_entities.get(lbl, []))
            found_facts = []

            # 2 hops to pick up intermediate facts
            for hop in range(2):
                for subj, obj, fact_text in extra_triples:
                    if fact_text in found_facts:
                        continue
                    # Check if any known entity is in the subject or object
                    match = False
                    for e in ents:
                        if len(e) > 2 and (e in subj.lower() or e in obj.lower()):
                            match = True
                            break
                    if match:
                        found_facts.append(fact_text)
                        ents.add(subj.lower())
                        ents.add(obj.lower())

            bridged_facts[lbl] = found_facts
            candidate_entities[lbl] = ents

        images = data.get("images") or []
        
        # Handle context whether it is a list or a single string
        raw_context = data.get("context") or []
        if isinstance(raw_context, str):
            context_list = [raw_context]
        else:
            context_list = [str(c) for c in raw_context]

        for i, label in enumerate(data["image_labels"]):
            img_path = images[i] if i < len(images) else None
            
            # Combine direct facts and bridged intermediate facts
            facts = direct_facts.get(label, []) + bridged_facts.get(label, [])
            
            # Collect context sentences mentioning this figure/image
            context_mentions = []
            for ctx in context_list:
                if str(label).lower() in ctx.lower():
                    context_mentions.append(ctx)
            
            # Combine into candidate text
            cand_text = str(label) + ". " + " ".join(facts)
            if context_mentions:
                cand_text += " " + " ".join(context_mentions)

            # Find neighbor figures in the subgraph (connected by facts or entities)
            neighbors = []
            for other in data["image_labels"]:
                other_str = str(other)
                if other_str == str(label):
                    continue
                shared = False
                if label in candidate_entities and other in direct_entities:
                    if len(candidate_entities[label].intersection(direct_entities[other])) > 0:
                        shared = True
                if other_str in fig_nodes or shared:
                    neighbors.append(other_str)
            
            candidates[str(label)] = Candidate(
                id=str(label),
                text=cand_text.strip(),
                visual_ref=img_path,
                neighbors=neighbors
            )

        gt_data = data.get("image_to_find") or data.get("ground_truth") or data.get("evidence") or []
    else:
        # Fallback for synthetic or simple test data
        cands_list = data.get("candidates") or []
        for i, c in enumerate(cands_list):
            cid = str(c.get("id", f"c_{i}"))
            candidates[cid] = Candidate(
                id=cid,
                text=c.get("text", ""),
                visual_ref=c.get("visual_ref"),
                neighbors=list(c.get("neighbors", []))
            )
        gt_data = data.get("evidence") or data.get("ground_truth") or []

    # Clean ground truth ids and match case-insensitively
    raw_gt = []
    if isinstance(gt_data, (str, int)):
        raw_gt.append(str(gt_data))
    else:
        for x in gt_data:
            if isinstance(x, dict):
                raw_gt.append(str(x.get("id", "")))
            else:
                raw_gt.append(str(x))

    cand_map = {}
    for cid in candidates:
        cand_map[cid.lower().strip()] = cid

    gt_ids = set()
    for g in raw_gt:
        clean = g.strip()
        if clean.lower() in cand_map:
            gt_ids.add(cand_map[clean.lower()])
        else:
            gt_ids.add(clean)

    return CRITSample(qid, qtext, candidates, gt_ids)

def load_crit_dataset(dataset_path="KU-MIIL/CRIT", benchmark_name="scientific_paper", split="train"):
    if os.path.isfile(dataset_path):
        with open(dataset_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        return [normalize_crit_record(item) for item in raw_data]

    cache_path = os.path.expanduser("~/.cache/huggingface/hub/datasets--KU-MIIL--CRIT/snapshots/*")
    snapshots = glob.glob(cache_path)
    target_file = f"{benchmark_name}_benchmark_total_for_eval_refined.json"

    for snap in snapshots:
        file_path = os.path.join(snap, target_file)
        if os.path.isfile(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            return [normalize_crit_record(item) for item in raw_data]

    from datasets import load_dataset
    ds = load_dataset(dataset_path, data_files=target_file, split=split)
    return [normalize_crit_record(item) for item in ds]

def create_synthetic_sample():
    c1 = Candidate(id="c1", text="Fig 3A shows phosphorylation kinetics over 60 mins.", neighbors=["c2"])
    c2 = Candidate(id="c2", text="Western blot membrane corresponding to Fig 3A band intensities.", neighbors=["c1", "c3"])
    c3 = Candidate(id="c3", text="Table S2 control baseline untreated cell counts.", neighbors=["c2"])
    c4 = Candidate(id="c4", text="Irrelevant distractor discussion on protocol buffer pH.", neighbors=[])
    
    return CRITSample(
        query_id="q_test_1",
        query_text="What are the control baseline values for phosphorylation in Figure 3A?",
        candidates={"c1": c1, "c2": c2, "c3": c3, "c4": c4},
        ground_truth_ids={"c1", "c3"}
    )

if __name__ == "__main__":
    sample = create_synthetic_sample()
    assert len(sample.candidates) == 4
    assert sample.ground_truth_ids == {"c1", "c3"}
    print("data_loader.py checks passed.")
