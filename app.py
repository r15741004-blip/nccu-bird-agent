import argparse
import inspect
import os
import sys
import gradio as gr
from agent_core import (
    BIRD_PHOTOS_DIR,
    NCCUBirdRAG,
    evaluate_quiz_turn,
    stage1_planning,
    stage2_generate_with_details,
)

BIRD_PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

print("正在載入政大鳥世界知識庫...")
rag_kb = NCCUBirdRAG(lazy_index=True)
print("✅ 歡迎來到政大鳥世界準備完成！")


PASTEL_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #fdf2f8 0%, #eff8ff 52%, #fce7f3 100%) !important;
    font-family: "Noto Sans TC", "Microsoft JhengHei", sans-serif !important;
}

.hero-banner {
    background: linear-gradient(120deg, rgba(251, 207, 232, 0.55) 0%, rgba(186, 230, 253, 0.55) 100%);
    border: 2px solid #f9a8d4;
    border-radius: 20px;
    padding: 20px 26px;
    margin-bottom: 12px;
    box-shadow: 0 8px 24px rgba(244, 114, 182, 0.12);
}

.hero-banner h1 {
    color: #9d174d !important;
    margin-bottom: 6px !important;
}

.hero-banner p {
    color: #1e3a5f !important;
    font-size: 15px !important;
    margin: 0 !important;
}

.pastel-card {
    background: rgba(255, 255, 255, 0.88) !important;
    border: 1.5px solid #bae6fd !important;
    border-radius: 18px !important;
    padding: 18px !important;
    box-shadow: 0 6px 20px rgba(56, 189, 248, 0.10) !important;
}

.pastel-quiz-card {
    background: linear-gradient(135deg, rgba(253, 242, 248, 0.92) 0%, rgba(240, 249, 255, 0.92) 100%) !important;
    border: 2px solid #f472b6 !important;
    border-radius: 18px !important;
    padding: 16px !important;
    margin-top: 12px !important;
}

.pastel-primary-btn button,
button.pastel-primary-btn {
    background: linear-gradient(90deg, #f472b6 0%, #60a5fa 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 14px rgba(244, 114, 182, 0.28) !important;
}

.pastel-primary-btn button:hover,
button.pastel-primary-btn:hover {
    opacity: 0.93 !important;
    transform: translateY(-1px);
}

.pastel-soft-btn button,
button.pastel-soft-btn {
    background: #e0f2fe !important;
    border: 1.5px solid #7dd3fc !important;
    color: #0369a1 !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
}

.pastel-pink-btn button,
button.pastel-pink-btn {
    background: #fce7f3 !important;
    border: 1.5px solid #f9a8d4 !important;
    color: #9d174d !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
}
"""

PASTEL_THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.pink,
    secondary_hue=gr.themes.colors.sky,
    neutral_hue=gr.themes.colors.slate,
).set(
    body_background_fill="linear-gradient(135deg, #fdf2f8 0%, #eff8ff 100%)",
    block_background_fill="rgba(255, 255, 255, 0.9)",
    block_border_color="#bae6fd",
    block_radius="16px",
    button_primary_background_fill="linear-gradient(90deg, #f472b6 0%, #60a5fa 100%)",
    button_primary_text_color="#ffffff",
    input_background_fill="#ffffff",
    input_border_color="#f9a8d4",
)


def _clean_api_key(api_key_input: str):
    cleaned = (api_key_input or "").strip()
    return cleaned if cleaned else None


def _has_env_key() -> bool:
    return bool((os.getenv("OPENAI_API_KEY") or "").strip())


def _key_status_markdown(api_key_input: str) -> str:
    typed = (api_key_input or "").strip()
    if typed:
        if typed.startswith("gsk_"):
            return "🟢 **已輸入 Groq 金鑰**，可以直接開始查詢或挑戰猜謎！"
        if typed.startswith("sk-or-"):
            return "🟢 **已輸入 OpenRouter 金鑰**，可以直接開始查詢或挑戰猜謎！"
        if typed.startswith("sk-"):
            return "🟢 **已輸入 OpenAI 金鑰**，可以直接開始查詢或挑戰猜謎！"
        return "🟡 **提醒**：金鑰通常以 `sk-`（OpenAI / OpenRouter）或 `gsk_`（Groq）開頭，請確認是否複製完整。"
    if _has_env_key():
        return "🟢 **已完成環境金鑰設定**，你可以直接開始探索政大鳥世界！"
    return "🔴 **尚未設定金鑰**：請先在上方貼上你的服務金鑰，再點擊「開始探索」。"


def _format_photo_note(photos, show_tip_when_empty: bool) -> tuple:
    if photos:
        return gr.update(value=photos, visible=True), gr.update(value="", visible=False)
    if show_tip_when_empty:
        return (
            gr.update(value=[], visible=False),
            gr.update(
                value="📷 *小提醒：把對應鳥名的照片放到 `bird_photos/` 資料夾後，這裡就會自動展示鳥兒照片喔！*",
                visible=True,
            ),
        )
    return gr.update(value=[], visible=False), gr.update(value="", visible=False)


def run_exploration(user_input, ui_mode, api_key_input):
    key = _clean_api_key(api_key_input)
    try:
        plan_json = stage1_planning(user_input, ui_mode, api_key=key)
    except Exception as e:
        return (
            f"⚠️ **目前還無法連線喔！** 請確認上方「🔑 金鑰設定」是否已填妥正確的金鑰（支援 `sk-` 或 `gsk_`），再試一次。\n\n> 🔍 錯誤細節：`{type(e).__name__}: {e}`",
            gr.update(value=[], visible=False),
            gr.update(value="", visible=False),
            None,
            gr.update(visible=False),
            "",
        )

    try:
        result = stage2_generate_with_details(plan_json, rag_kb, api_key=key)
    except Exception as e:
        return (
            f"⚠️ **生成回覆時發生連線錯誤**：`{type(e).__name__}: {e}`",
            gr.update(value=[], visible=False),
            gr.update(value="", visible=False),
            None,
            gr.update(visible=False),
            "",
        )

    quiz_state = result["quiz_state"]
    quiz_visible = bool(quiz_state and quiz_state.get("active"))
    photos = result.get("bird_photos", [])
    show_photo_tip = not quiz_visible and not any(
        k in result["response"] for k in ("請問你想查詢", "請輸入有效的月份", "尚未設定")
    )
    gallery_update, tip_update = _format_photo_note(photos, show_photo_tip)
    return (
        result["response"],
        gallery_update,
        tip_update,
        quiz_state,
        gr.update(visible=quiz_visible),
        "",
    )


def handle_quiz_action(action, guess_text, quiz_state, api_key_input):
    key = _clean_api_key(api_key_input)
    feedback, updated_state = evaluate_quiz_turn(
        user_guess=guess_text,
        action=action,
        quiz_state=quiz_state,
        rag_kb=rag_kb,
        api_key=key,
    )
    revealed_photos = (updated_state or {}).get("revealed_photos", [])
    show_tip = bool(updated_state and updated_state.get("solved") and not revealed_photos)
    gallery_update, tip_update = _format_photo_note(revealed_photos, show_tip)
    clear_input = (
        ""
        if action == "guess" and updated_state and updated_state.get("solved")
        else guess_text
    )
    return feedback, updated_state, clear_input, gallery_update, tip_update


_env_ready = _has_env_key()
_key_accordion_title = (
    "🔑 金鑰設定（✅ 已完成設定，點此可更換金鑰）"
    if _env_ready
    else "🔑 第一步：請先輸入金鑰即可開始使用"
)

_blocks_kwargs = {"title": "歡迎來到政大鳥世界"}
_launch_kwargs = {"allowed_paths": [str(BIRD_PHOTOS_DIR)]}
if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
    _blocks_kwargs["theme"] = PASTEL_THEME
    _blocks_kwargs["css"] = PASTEL_CSS
else:
    _launch_kwargs["theme"] = PASTEL_THEME
    _launch_kwargs["css"] = PASTEL_CSS

with gr.Blocks(**_blocks_kwargs) as demo:
    quiz_state = gr.State(value=None)

    with gr.Column(elem_classes=["hero-banner"]):
        gr.Markdown("# 🐦 歡迎來到政大鳥世界")
        gr.Markdown(
            "專為政大學生與來訪旅人打造的校園賞鳥嚮導！輸入你想查詢的月份或鳥兒名稱，"
            "就能立刻看見真實觀察紀錄中最常見的鳥種、校園觀察熱點與一首好心情 K-pop 音樂，還能挑戰賞鳥猜謎！"
        )

    with gr.Accordion(_key_accordion_title, open=not _env_ready):
        with gr.Row():
            api_key_box = gr.Textbox(
                label="貼上你的服務金鑰",
                placeholder="貼上以 sk-（OpenAI/OpenRouter）或 gsk_（Groq）開頭的金鑰（已設定過可直接留空）",
                type="password",
                scale=3,
            )
            key_status_md = gr.Markdown(_key_status_markdown(""))
        api_key_box.change(
            fn=_key_status_markdown,
            inputs=[api_key_box],
            outputs=[key_status_md],
        )

    with gr.Row():
        with gr.Column(scale=1, elem_classes=["pastel-card"]):
            mode_radio = gr.Radio(
                choices=["一般賞鳥推薦", "政大賞鳥猜謎挑戰"],
                value="一般賞鳥推薦",
                label="1️⃣ 選擇體驗模式",
            )
            user_textbox = gr.Textbox(
                label="2️⃣ 輸入月份或想找的鳥",
                placeholder="例如：1月、7月、請問在政大幾月最容易看到五色鳥？",
                lines=2,
            )

            gr.Examples(
                examples=[
                    ["1月", "一般賞鳥推薦"],
                    ["7月", "一般賞鳥推薦"],
                    ["請問在政大幾月最容易看到臺灣藍鵲？", "一般賞鳥推薦"],
                    ["10月", "政大賞鳥猜謎挑戰"],
                ],
                inputs=[user_textbox, mode_radio],
                label="💡 點點看快速範例",
            )

            run_btn = gr.Button(
                "🔍 開始探索",
                variant="primary",
                elem_classes=["pastel-primary-btn"],
            )

        with gr.Column(scale=2, elem_classes=["pastel-card"]):
            gr.Markdown("### ✨ 政大校園賞鳥推薦")
            output_display = gr.Markdown(
                "👈 請在左側選擇模式並輸入月份或問題，點擊「**🔍 開始探索**」一起發現政大的鳥兒世界！"
            )

            bird_gallery = gr.Gallery(
                label="📸 鳥兒寫真圖鑑",
                columns=3,
                object_fit="cover",
                height="auto",
                allow_preview=True,
                visible=False,
            )
            photo_tip_md = gr.Markdown("", visible=False)

            with gr.Group(visible=False, elem_classes=["pastel-quiz-card"]) as quiz_panel:
                gr.Markdown("### 🎮 賞鳥猜謎互動作答區")
                quiz_guess_box = gr.Textbox(
                    label="猜猜看我是誰？",
                    placeholder="輸入鳥種名稱，例如：灰鶺鴒、白頭翁、綠繡眼...",
                )
                with gr.Row():
                    guess_btn = gr.Button(
                        "🎯 送出猜測",
                        variant="primary",
                        elem_classes=["pastel-primary-btn"],
                    )
                    hint_btn = gr.Button(
                        "💡 給我更多提示",
                        elem_classes=["pastel-soft-btn"],
                    )
                    reveal_btn = gr.Button(
                        "🎉 揭曉答案與歌曲",
                        elem_classes=["pastel-pink-btn"],
                    )
                quiz_feedback_md = gr.Markdown("")

    run_btn.click(
        fn=run_exploration,
        inputs=[user_textbox, mode_radio, api_key_box],
        outputs=[
            output_display,
            bird_gallery,
            photo_tip_md,
            quiz_state,
            quiz_panel,
            quiz_feedback_md,
        ],
    )

    guess_btn.click(
        fn=lambda g, s, k: handle_quiz_action("guess", g, s, k),
        inputs=[quiz_guess_box, quiz_state, api_key_box],
        outputs=[quiz_feedback_md, quiz_state, quiz_guess_box, bird_gallery, photo_tip_md],
    )
    hint_btn.click(
        fn=lambda g, s, k: handle_quiz_action("hint", g, s, k),
        inputs=[quiz_guess_box, quiz_state, api_key_box],
        outputs=[quiz_feedback_md, quiz_state, quiz_guess_box, bird_gallery, photo_tip_md],
    )
    reveal_btn.click(
        fn=lambda g, s, k: handle_quiz_action("reveal", g, s, k),
        inputs=[quiz_guess_box, quiz_state, api_key_box],
        outputs=[quiz_feedback_md, quiz_state, quiz_guess_box, bird_gallery, photo_tip_md],
    )

def launch_app(share: bool | None = None, server_port: int | None = None) -> None:
    """啟動「歡迎來到政大鳥世界」Gradio 網頁介面（在 Colab 中自動啟用公開連結）。"""
    in_colab = "google.colab" in sys.modules
    use_share = in_colab if share is None else share
    kwargs = dict(_launch_kwargs)
    if use_share:
        kwargs["share"] = True
    if server_port is not None:
        kwargs["server_port"] = server_port
    demo.launch(**kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="啟動歡迎來到政大鳥世界 Gradio 網站")
    parser.add_argument("--share", action="store_true", help="產生公開 gradio.live 連結")
    parser.add_argument("--port", type=int, default=None, help="指定本機連接埠")
    args = parser.parse_args()
    launch_app(share=True if args.share else None, server_port=args.port)
