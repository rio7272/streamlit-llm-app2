import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
import os

# 環境変数の読み込み（ローカル開発用）
load_dotenv()

# OpenAI APIキーの設定（ローカルとクラウド両対応）
try:
    if "OPENAI_API_KEY" in st.secrets:
        OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
    else:
        OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
except FileNotFoundError:
    # ローカル開発時（secrets.tomlがない場合）
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# LLMからの回答を取得する関数
def get_llm_response(input_text, expert_type):
    """
    入力テキストと専門家の種類を基にLLMからの回答を取得する。

    Args:
        input_text (str): ユーザーが入力したテキスト。
        expert_type (str): 選択された専門家の種類。

    Returns:
        str: LLMからの回答。
    """
    # 専門家の種類に応じたシステムメッセージを設定
    system_message = {
        "医療": "あなたは医療の専門家です。患者の症状や健康に関する質問に答えてください。",
        "法律": "あなたは法律の専門家です。法律に関する質問に正確に答えてください。",
    }.get(expert_type, "あなたは知識豊富なアシスタントです。")

    # OpenAI APIキーが設定されているか確認
    if not OPENAI_API_KEY:
        return "OpenAI APIキーが設定されていません。Streamlit Cloudの「Settings」→「Secrets」で設定してください。"

    # LLMモデルの初期化
    try:
        llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, temperature=0.7)
    except Exception as e:
        return f"LLMの初期化中にエラーが発生しました: {str(e)}"

    # プロンプトの作成
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=input_text)
    ]

    # LLMからの回答を取得
    try:
        response = llm.invoke(messages)  # llm() から llm.invoke() に変更
        return response.content
    except Exception as e:
        return f"LLMからの応答取得中にエラーが発生しました: {str(e)}"

# Streamlitアプリの構築
st.title("LangChainを使ったLLMアプリ")

# アプリの概要を表示
st.write("""
このアプリでは、以下の操作が可能です：
1. 入力フォームに質問を入力してください。
2. ラジオボタンで専門家の種類を選択してください（医療または法律）。
3. 送信ボタンを押すと、選択した専門家の視点でLLMが回答します。
""")

# 入力フォーム
input_text = st.text_area("質問を入力してください：")

# ラジオボタンで専門家の種類を選択
expert_type = st.radio(
    "専門家の種類を選択してください：",
    ("医療", "法律")
)

# 送信ボタン
if st.button("送信"):
    if input_text.strip():
        # LLMからの回答を取得
        response = get_llm_response(input_text, expert_type)
        # 回答を表示
        st.write("### 回答")
        st.write(response)
    else:
        st.warning("質問を入力してください！")