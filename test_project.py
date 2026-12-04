import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from build_knowledge_base import build_knowledge_base, is_non_species  # noqa: E402
import agent_core  # noqa: E402


class FakeOpenAIClient:
    """離線測試用的 Mock OpenAI Client，提供決定性 Embedding 與可控 Chat 回覆。"""

    def __init__(self, chat_reply: str = ""):
        self.chat_reply = chat_reply
        self.embeddings = self._Embeddings()
        self.chat = self._Chat(self)

    class _Embeddings:
        def create(self, input, model):  # noqa: A002
            data = []
            for text in input:
                # 以字元編碼雜湊產生固定 16 維決定性向量
                vec = [0.0] * 16
                for idx, ch in enumerate(text):
                    vec[(ord(ch) + idx) % 16] += 1.0
                norm = sum(v * v for v in vec) ** 0.5 or 1.0
                vec = [v / norm for v in vec]
                data.append(SimpleNamespace(embedding=vec))
            return SimpleNamespace(data=data)

    class _Chat:
        def __init__(self, outer):
            self.outer = outer
            self.completions = self._Completions(outer)

        class _Completions:
            def __init__(self, outer):
                self.outer = outer

            def create(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=self.outer.chat_reply)
                        )
                    ]
                )


def test_build_knowledge_base_matches_Proposal_rules():
    assert is_non_species("鳩鴿科")
    assert is_non_species("鳳頭蒼鷹/松雀鷹")
    assert not is_non_species("金背鳩")

    month_md, species_md = build_knowledge_base(
        ROOT_DIR / "ebird_L4285691__2022_2026_1_12_barchart.txt",
        ROOT_DIR / "nccu_birds_by_month.md",
        ROOT_DIR / "nccu_birds_by_species.md",
        write_files=False,
    )
    assert "清單數：24" in month_md
    assert "清單數：3（資料量極少，結果不可靠）" in month_md
    assert "金背鳩：96%" in month_md

    generated_species = set(re.findall(r"^## (.+)$", species_md, flags=re.MULTILINE))
    existing_species = set(
        re.findall(
            r"^## (.+)$",
            (ROOT_DIR / "nccu_birds_by_species.md").read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    )
    assert len(generated_species) == 70
    assert generated_species == existing_species


def test_locations_and_songs_cover_all_70_species():
    extra = json.loads(
        (ROOT_DIR / "bird_locations_songs.json").read_text(encoding="utf-8")
    )
    species_md = (ROOT_DIR / "nccu_birds_by_species.md").read_text(encoding="utf-8")
    all_species = set(re.findall(r"^## (.+)$", species_md, flags=re.MULTILINE))

    assert set(extra["species_info"].keys()) == all_species
    assert set(extra["monthly_songs"].keys()) == {str(m) for m in range(1, 13)}
    for sp, info in extra["species_info"].items():
        assert info["locations"], f"{sp} 缺少地點"
        assert info["features"], f"{sp} 缺少特徵"
        assert info["fun_fact"], f"{sp} 缺少生態小知識"
        assert info["song"], f"{sp} 缺少 K-pop 歌曲"


def test_rag_indexing_cache_and_alias_resolution(tmp_path):
    fake_client = FakeOpenAIClient()
    rag = agent_core.NCCUBirdRAG(
        cache_dir=tmp_path / "rag_cache",
        client=fake_client,
        lazy_index=False,
    )
    # 12 month + 70 species + 70 location + 12 monthly_song = 164
    assert len(rag.chunks) == 164
    assert (tmp_path / "rag_cache" / "faiss.index").exists()

    assert rag.resolve_species_alias("綠繡眼") == "斯氏繡眼(綠繡眼)"
    assert rag.resolve_species_alias("台灣藍鵲") == "臺灣藍鵲"
    assert rag.resolve_species_alias("大笨鳥") == "黑冠麻鷺"

    jan = rag.retrieve_by_month(1)
    assert jan["key"] == "1"
    assert jan["checklists"] == 24
    assert jan["birds"][0] == ("金背鳩", "96%")

    sp = rag.retrieve_by_species("綠繡眼")
    assert sp["key"] == "斯氏繡眼(綠繡眼)"


def test_stage1_planning_normalization():
    mock_client = FakeOpenAIClient(
        chat_reply=json.dumps(
            {
                "intent": "month_recommend",
                "month": 1,
                "target_species": None,
                "top_n": 99,  # 應被限縮為 6
                "recommend_song": True,
                "need_clarify": False,
            }
        )
    )
    plan = json.loads(
        agent_core.stage1_planning("1月", "一般賞鳥推薦", client=mock_client)
    )
    assert plan["month"] == 1
    assert plan["top_n"] == 6
    assert plan["need_clarify"] is False

    quiz_client = FakeOpenAIClient(
        chat_reply=json.dumps(
            {
                "intent": "month_recommend",
                "month": 10,
                "target_species": None,
                "top_n": 5,
                "recommend_song": True,
                "need_clarify": False,
            }
        )
    )
    quiz_plan = json.loads(
        agent_core.stage1_planning("10月", "政大賞鳥猜謎挑戰", client=quiz_client)
    )
    assert quiz_plan["intent"] == "quiz"
    assert 0 <= quiz_plan["quiz_bird_rank"] <= 7


def test_stage2_low_sample_warning_and_quiz_flow(tmp_path):
    fake_client = FakeOpenAIClient(
        chat_reply="線索一：我在指南溪常見，線索二：灰鶺鴒尾巴很長。"
    )
    rag = agent_core.NCCUBirdRAG(
        cache_dir=tmp_path / "rag_cache",
        client=fake_client,
        lazy_index=False,
    )

    # 測試 7 月低樣本警語 + 猜謎防洩漏
    quiz_plan = json.dumps(
        {
            "intent": "quiz",
            "month": 7,
            "target_species": None,
            "top_n": 5,
            "recommend_song": True,
            "need_clarify": False,
            "quiz_bird_rank": 0,
        }
    )
    res = agent_core.stage2_generate_with_details(quiz_plan, rag, client=fake_client)
    assert "資料量少，僅供參考" in res["response"]
    assert "3 份" in res["response"]
    assert res["quiz_state"]["active"] is True
    secret_bird = res["quiz_state"]["secret_bird"]

    # 測試答錯回饋
    wrong_msg, state_after_wrong = agent_core.evaluate_quiz_turn(
        "企鵝", "guess", res["quiz_state"], rag, client=fake_client
    )
    assert state_after_wrong["attempts"] == 1
    assert state_after_wrong["solved"] is False
    assert secret_bird not in wrong_msg

    # 測試答對獎勵
    right_msg, state_after_right = agent_core.evaluate_quiz_turn(
        secret_bird, "guess", state_after_wrong, rag, client=fake_client
    )
    assert state_after_right["solved"] is True
    assert secret_bird in right_msg
    assert "K-pop" in right_msg


def test_bird_photo_matching_with_aliases(tmp_path):
    photos_dir = tmp_path / "bird_photos"
    photos_dir.mkdir()
    (photos_dir / "金背鳩.jpg").write_bytes(b"fakejpg")
    (photos_dir / "綠繡眼.PNG").write_bytes(b"fakepng")
    (photos_dir / "台灣藍鵲.webp").write_bytes(b"fakewebp")

    aliases = {
        "綠繡眼": "斯氏繡眼(綠繡眼)",
        "台灣藍鵲": "臺灣藍鵲",
    }
    assert agent_core.find_bird_photo("金背鳩", aliases, photos_dir).name == "金背鳩.jpg"
    assert (
        agent_core.find_bird_photo("斯氏繡眼(綠繡眼)", aliases, photos_dir).name
        == "綠繡眼.PNG"
    )
    assert (
        agent_core.find_bird_photo("臺灣藍鵲", aliases, photos_dir).name
        == "台灣藍鵲.webp"
    )
    assert agent_core.find_bird_photo("企鵝", aliases, photos_dir) is None

