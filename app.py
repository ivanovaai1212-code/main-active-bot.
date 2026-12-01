import os
import threading
from flask import Flask
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from langchain_community.vectorstores import FAISS
from langchain_gigachat.embeddings import GigaChatEmbeddings
from langchain_gigachat.chat_models import GigaChat
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA

# --- Веб-сервер для Render (чтобы не было ошибки портов) ---
web_app = Flask(__name__)

@web_app.route('/')
def home():
    return "Bot is running!"

@web_app.route('/health')
def health():
    return "OK"

def run_web_server():
    port = int(os.environ.get("PORT", 8080))
    web_app.run(host='0.0.0.0', port=port)

# --- Логика бота ---
TOKEN = os.environ.get("TELEGRAM_TOKEN")
GIGACHAT_KEY = os.environ.get("GIGACHAT_KEY")

vectorstore = None
qa_chain = None

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Привет! Загрузи мне файл с FAQ (TXT), и я буду отвечать на вопросы.")

async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    global vectorstore, qa_chain
    await update.message.reply_text("⏳ Обрабатываю документ...")
    file = await update.message.document.get_file()
    file_bytes = await file.download_as_bytearray()
    text = file_bytes.decode('utf-8', errors='ignore')
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.create_documents([text])
    embeddings = GigaChatEmbeddings(credentials=GIGACHAT_KEY, verify_ssl_certs=False)
    vectorstore = FAISS.from_documents(docs, embeddings)
    llm = GigaChat(credentials=GIGACHAT_KEY, verify_ssl_certs=False)
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=vectorstore.as_retriever(search_kwargs={"k": 3}))
    await update.message.reply_text("✅ База знаний готова! Задавайте вопросы.")

async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if qa_chain is None:
        await update.message.reply_text("Сначала загрузи мне файл с FAQ.")
        return
    await update.message.chat.send_action(action="typing")
    result = qa_chain.invoke({"query": update.message.text})
    await update.message.reply_text(result['result'])

def main():
    # Запускаем веб-сервер в отдельном потоке
    threading.Thread(target=run_web_server, daemon=True).start()
    
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, answer))
    print("Бот запущен...")
    app.run_polling()

if __name__ == "__main__":
    main()
