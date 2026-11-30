"""Tests for dialog2flow graphs and the flow-based scores (DialogFlowPPL, DialogFlowScore), with a fake encoder."""
import os
import zlib

import numpy as np
import pytest

from sdialog import Dialog, Turn
from sdialog.evaluation import DialogFlowPPL, DialogFlowScore
from sdialog.evaluation.dialog2flow import dialog2graph, DEFAULT_TOKEN_START
from sdialog.evaluation.dialog2flow.extract_trajectories import dialog2trajectories, _sampled_agglomerative_clustering
from sdialog.evaluation.dialog2flow.util import get_cluster_label, init_gpt
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeEncoder:
    """Bag-of-words sentence encoder: similar sentences get similar vectors, no model is loaded."""

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        embs = []
        for text in ([texts] if single else list(texts)):
            v = np.zeros(32, dtype=np.float32)
            for word in text.lower().split():
                v[zlib.crc32(word.encode()) % 32] += 1
            embs.append(v / (np.linalg.norm(v) or 1))
        embs = np.array(embs)
        return embs[0] if single else embs


@pytest.fixture(autouse=True)
def fake_encoder(monkeypatch):
    monkeypatch.setattr("sdialog.evaluation.dialog2flow.extract_trajectories.SentenceTransformer", FakeEncoder)
    monkeypatch.setattr("sdialog.evaluation.base.SentenceTransformer", FakeEncoder)


def support_dialog(i=0):
    return Dialog(id=f"d{i}", turns=[
        Turn(speaker="Customer", text="hello i need help with my order"),
        Turn(speaker="Bot", text="sure what is your order number"),
        Turn(speaker="Customer", text=f"my order number is {i}"),
        Turn(speaker="Bot", text="thanks your order will arrive tomorrow"),
        Turn(speaker="Customer", text="great thank you bye"),
        Turn(speaker="Bot", text="you are welcome goodbye"),
    ])


REFERENCE = [support_dialog(i) for i in range(4)]
UNRELATED = Dialog(turns=[
    Turn(speaker="Customer", text="what is the weather on mars"),
    Turn(speaker="Bot", text="purple elephants dance quietly"),
    Turn(speaker="Customer", text="seven bananas sing loudly"),
    Turn(speaker="Bot", text="mountains swim in green rivers"),
])


def flow_kwargs(tmp_path):
    return {"output_path": str(tmp_path / "d2f"), "verbose": False}


def test_dialog2graph(tmp_path):
    graph, nodes = dialog2graph(REFERENCE, system_speaker_name="Bot", node_llm_labels_enabled=False,
                                out_png=False, **flow_kwargs(tmp_path))
    node_ids = [n for n in nodes if not n.startswith("_")]
    assert any(n.startswith("s") for n in node_ids) and any(n.startswith("u") for n in node_ids)
    assert DEFAULT_TOKEN_START in graph.nodes
    assert graph.number_of_edges() > 0
    assert nodes["_metadata"]["speakers"] == {"bot": "system", "customer": "user"}
    for info in (nodes[n] for n in node_ids):
        assert len(info["centroid-embedding"]) == 32


class FakeLabelsLLM(BaseChatModel):
    """Chat model answering every cluster with the same canonical form, as the labeling prompt asks."""
    calls: list = []

    @property
    def _llm_type(self):
        return "fake-labels"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        answer = AIMessage(content='Canonical form is: "ask order number"')
        return ChatResult(generations=[ChatGeneration(message=answer)])


def test_cluster_label_with_model_instance():
    llm = FakeLabelsLLM(calls=[])
    init_gpt(llm)
    assert get_cluster_label.func(["what is your order number", "your order number please"], "fake") == \
        "Ask order number"
    assert "what is your order number" in llm.calls[0][-1].content  # the utterances are in the prompt


@pytest.mark.parametrize("model_name", ["ollama:qwen3:14b", "qwen3:14b", "openai:gpt-4.1", "gpt-4.1",
                                        "anthropic:claude-sonnet-4-5"])
def test_cluster_label_model_names(model_name, monkeypatch):
    """Node labels used to send the model name as-is to Ollama or OpenAI: provider prefixes broke them."""
    created = []

    def fake_get_llm_model(name, **kwargs):
        created.append((name, kwargs))
        return FakeLabelsLLM(calls=[])

    monkeypatch.setattr("sdialog.util.get_llm_model", fake_get_llm_model)
    init_gpt(model_name, seed=7)
    assert created[0][0] == model_name  # sdialog resolves the provider, as for any other model
    assert get_cluster_label.func(["what is your order number"], model_name) == "Ask order number"


def test_dialog2graph_with_llm_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # labels are cached in ./__cache__
    _, nodes = dialog2graph(REFERENCE, system_speaker_name="Bot", node_llm_labels_model=FakeLabelsLLM(calls=[]),
                            out_png=False, **flow_kwargs(tmp_path))
    names = {nodes[n]["name"] for n in nodes if not n.startswith("_")}
    assert names == {"Ask order number"}


def test_dialog2graph_system_speaker_not_first(tmp_path):
    # The customer speaks first, but the bot is the system: it must not be mapped to "user"
    _, nodes = dialog2graph(REFERENCE, system_speaker_name="Bot", node_llm_labels_enabled=False, out_png=False,
                            **flow_kwargs(tmp_path))
    assert nodes["_metadata"]["speakers"]["bot"] == "system"


def test_dialog2graph_from_folder_and_interactive(tmp_path):
    folder = tmp_path / "dialogs"
    folder.mkdir()
    for dialog in REFERENCE:
        dialog.to_file(str(folder / f"{dialog.id}.json"))
    (folder / "notes.md").write_text("ignored")
    graph, nodes = dialog2graph(str(folder), node_llm_labels_enabled=False, out_png=False, out_interactive=True,
                                use_closest_as_centroid_emb=True, verbose=False)
    assert graph.number_of_nodes() > 2
    assert os.path.exists(folder / "dialog2flow")
    html = [os.path.join(root, f) for root, _, files in os.walk(folder / "dialog2flow") for f in files
            if f == "graph.html"]
    assert html and "graph_happy_path" in open(html[0]).read()
    assert all("closest-embedding" in nodes[n] for n in nodes if not n.startswith("_"))


def test_dialog2trajectories(tmp_path):
    path = dialog2trajectories(REFERENCE, system_speaker_name="Bot", thresholds=[0.6, 0.6], dendrogram=True,
                               **flow_kwargs(tmp_path))
    assert os.path.exists(path) and path.endswith(".json")
    with pytest.raises(ValueError):
        dialog2trajectories([{"not": "a dialog"}], **flow_kwargs(tmp_path))


def test_dialog2trajectories_encodes_each_unique_text_once(tmp_path, monkeypatch):
    """Repeated utterances are encoded once, and every turn still gets the embedding of its own text."""
    encoded = []

    class CountingEncoder(FakeEncoder):
        def encode(self, texts, **kwargs):
            encoded.extend([texts] if isinstance(texts, str) else list(texts))
            return super().encode(texts, **kwargs)

    monkeypatch.setattr("sdialog.evaluation.dialog2flow.extract_trajectories.SentenceTransformer", CountingEncoder)
    dialog2trajectories(REFERENCE, system_speaker_name="Bot", thresholds=[0.6, 0.6], dendrogram=False,
                        **flow_kwargs(tmp_path))
    all_texts = [t.text for d in REFERENCE for t in d.turns]
    assert len(encoded) == len(set(encoded)) == len(set(all_texts)) < len(all_texts)


def renamed(dialogs, names):
    return [Dialog(id=d.id, turns=[Turn(speaker=names[t.speaker], text=t.text) for t in d.turns]) for d in dialogs]


@pytest.mark.parametrize("names,ai_speaker,expected", [
    ({"Customer": "User", "Bot": "System"}, "System", {"system": "system", "user": "user"}),  # as sdialog.datasets.STAR
    ({"Customer": "User", "Bot": "System"}, None, {"system": "system", "user": "user"}),
    ({"Customer": "User", "Bot": "Agent"}, None, {"user": "user", "agent": "system"}),  # "User" speaks first
])
def test_speakers_named_system_and_user(tmp_path, names, ai_speaker, expected):
    """Speakers literally named "System"/"User" used to be missing from the graph metadata, so scoring failed."""
    reference = renamed(REFERENCE, names)
    score = DialogFlowScore(reference, ai_speaker=ai_speaker, **flow_kwargs(tmp_path))
    assert score.speakers == expected
    assert 0 < score(renamed([UNRELATED], names)[0]) < score(renamed([support_dialog(9)], names)[0]) <= 1


def test_dendrogram_is_saved_without_showing_it(tmp_path, monkeypatch):
    """plt.show() blocked scripts and tests until the window was closed; the plots are saved to files instead."""
    import matplotlib.pyplot as plt

    def fail_show(*args, **kwargs):
        raise AssertionError("plt.show() must not be called")

    monkeypatch.setattr(plt, "show", fail_show)
    plt.close("all")
    dialog2trajectories(REFERENCE, system_speaker_name="Bot", thresholds=[0.6, 0.6], dendrogram=True,
                        **flow_kwargs(tmp_path))
    plots = sorted(os.listdir(tmp_path / "d2f" / "plots"))
    assert len(plots) == 2 and all(p.startswith("dendrogram_") and p.endswith(".png") for p in plots)
    assert plt.get_fignums() == []  # each plot is closed after saving, so the next one starts from a new figure


def test_dialog_flow_ppl(tmp_path):
    ppl = DialogFlowPPL(REFERENCE, ai_speaker="Bot", **flow_kwargs(tmp_path))
    assert ppl.name == "dfppl-ai"
    in_flow, out_of_flow = ppl(support_dialog(9)), ppl(UNRELATED)
    assert 0 < in_flow < out_of_flow
    known = DialogFlowPPL(REFERENCE, ai_speaker="Bot", use_only_known_edges=True, use_softmax=False,
                          **flow_kwargs(tmp_path))
    assert known.name == "dfppl-hard-ai-only-known"
    assert known(support_dialog(9)) > 0
    assert ppl(Dialog(turns=[])) is None  # no turns to score


def test_dialog_flow_score(tmp_path):
    score = DialogFlowScore(REFERENCE, ai_speaker="Bot", **flow_kwargs(tmp_path))
    assert score.name == "dfs-ai"
    assert 0 < score(UNRELATED) < score(support_dialog(9)) <= 1
    nodes, probs = score.get_node_sequence(support_dialog(9), probs=True)
    assert len(nodes) == len(probs) == 6 and nodes[0].startswith("u") and nodes[1].startswith("s")
    assert score.get_node_sequence(support_dialog(9)) == nodes
    with pytest.raises(ValueError, match="not found in the graph"):
        score(Dialog(turns=[Turn(speaker="Stranger", text="hi")]))

    # Reusing the graph and nodes of another score does not rebuild the graph
    reused = DialogFlowScore(REFERENCE, ai_speaker="Bot", graph=score.graph, nodes=score.nodes,
                             use_only_known_edges=True)
    assert reused.encoder is score.encoder and reused.name == "dfs-ai-only-known"
    assert reused(support_dialog(9)) > 0


def test_dialog_flow_score_only_ai_speaker(tmp_path):
    score = DialogFlowScore(REFERENCE, ai_speaker="Bot", use_only_ai_speaker=True, use_softmax=False,
                            **flow_kwargs(tmp_path))
    assert "user" not in score.knn_models
    assert all(n.startswith("s") for n in score.get_node_sequence(support_dialog(9)))
    assert score(support_dialog(9)) > score(UNRELATED)


def test_dialog_flow_score_from_folder(tmp_path):
    for dialog in REFERENCE:
        dialog.to_file(str(tmp_path / f"{dialog.id}.json"))
    assert DialogFlowScore(str(tmp_path), ai_speaker="Bot", verbose=False,
                           output_path=str(tmp_path / "d2f"))(support_dialog(9)) > 0
    with pytest.raises(ValueError):
        DialogFlowScore([])


def _trajectory_ids(path):
    # the clusters folder is named after the embedding model, as the trajectories file ("trajectories-<model>.json")
    model_name = os.path.splitext(os.path.basename(path))[0][len("trajectories-"):]
    with open(os.path.join(os.path.dirname(path), "clusters", model_name, "cluster-id-sequences.json")) as reader:
        return reader.read()


def test_max_clustering_turns_none_or_large_is_exact(tmp_path):
    """Nothing changes unless the option is set and a speaker has more turns than it."""
    runs = {}
    for name, max_turns in (("exact", None), ("large", 10_000)):
        path = dialog2trajectories(REFERENCE, system_speaker_name="Bot", thresholds=[0.6, 0.6], dendrogram=False,
                                   embedding_model="FakeEncoder", output_path=str(tmp_path / name), verbose=False,
                                   max_clustering_turns=max_turns)
        runs[name] = _trajectory_ids(path)
    assert runs["exact"] == runs["large"]


def test_max_clustering_turns_sampled_is_reproducible(tmp_path, caplog):
    dialogs = [support_dialog(i) for i in range(30)]
    runs = []
    for name in ("a", "b"):
        path = dialog2trajectories(dialogs, system_speaker_name="Bot", thresholds=[0.6, 0.6], dendrogram=True,
                                   embedding_model="FakeEncoder", output_path=str(tmp_path / name), verbose=False,
                                   max_clustering_turns=5)
        runs.append(_trajectory_ids(path))
    assert runs[0] == runs[1]  # same seed, same clusters
    assert "No dendrogram" in caplog.text  # there is no merge tree of all turns to plot
    graph, _ = dialog2graph(dialogs, system_speaker_name="Bot", node_llm_labels_enabled=False, out_png=False,
                            max_clustering_turns=5, **flow_kwargs(tmp_path))
    assert graph.number_of_edges() > 0


@pytest.mark.parametrize("bad", [0, 1, True, 2.5, "100"])
def test_max_clustering_turns_invalid(tmp_path, bad):
    with pytest.raises(ValueError, match="max_clustering_turns"):
        dialog2trajectories(REFERENCE, max_clustering_turns=bad, **flow_kwargs(tmp_path))


def test_large_exact_clustering_logs_hint(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr("sdialog.evaluation.dialog2flow.extract_trajectories.LARGE_CLUSTERING_HINT", 3)
    with caplog.at_level("INFO"):
        dialog2trajectories(REFERENCE, system_speaker_name="Bot", dendrogram=False, **flow_kwargs(tmp_path))
    assert "max_clustering_turns" in caplog.text


def _blobs(sizes, dim=16, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.eye(dim)[:len(sizes)]
    embs = np.concatenate([centers[k] + noise * rng.normal(size=(n, dim)) for k, n in enumerate(sizes)])
    truth = np.concatenate([[k] * n for k, n in enumerate(sizes)])
    return embs, truth


def test_sampled_agglomerative_clustering_recovers_clusters():
    embs, truth = _blobs([60, 40, 30])
    labels = _sampled_agglomerative_clustering(embs, max_turns=20, distance_threshold=0.5)
    assert sorted(set(labels)) == list(range(len(set(labels))))  # ids from 0 to n - 1
    assert len(set(zip(truth, labels))) == len(set(truth)) == len(set(labels))  # same partition as the truth
    fixed = _sampled_agglomerative_clustering(embs, max_turns=20, n_clusters=3)
    assert len(set(fixed)) == 3


def test_sampled_agglomerative_clustering_keeps_unsampled_rare_cluster():
    """A small group missed by the sample still gets its own cluster instead of joining a far one."""
    embs, truth = _blobs([80, 80, 3])
    for seed in range(5):
        labels = _sampled_agglomerative_clustering(embs, max_turns=6, distance_threshold=0.5, random_seed=seed)
        rare = set(labels[truth == 2])
        assert len(rare) == 1 and not rare & set(labels[truth != 2])


def test_sampled_agglomerative_clustering_is_reproducible():
    embs, _ = _blobs([50, 50, 5], noise=0.3)
    runs = [_sampled_agglomerative_clustering(embs, max_turns=20, distance_threshold=0.5, random_seed=7)
            for _ in range(2)]
    assert (runs[0] == runs[1]).all()


def test_dialog_flow_scores_accept_max_clustering_turns(tmp_path):
    score = DialogFlowScore(REFERENCE, ai_speaker="Bot", max_clustering_turns=3, **flow_kwargs(tmp_path))
    assert score.d2f_kwargs["max_clustering_turns"] == 3  # part of the cache key
    assert 0 < score(support_dialog(9)) <= 1
    ppl = DialogFlowPPL(REFERENCE, ai_speaker="Bot", max_clustering_turns=3, **flow_kwargs(tmp_path))
    assert ppl(support_dialog(9)) > 0
    exact = DialogFlowScore(REFERENCE, ai_speaker="Bot", **flow_kwargs(tmp_path))
    assert "max_clustering_turns" not in exact.d2f_kwargs  # unchanged cache key when the option is not used
