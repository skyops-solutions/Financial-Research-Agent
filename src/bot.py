"""
Telegram bot interface.

Commands:
  /start               — welcome message + instructions
  /companies           — list all indexed companies
  /fetch TICKER YEAR   — auto-download 10-K from SEC EDGAR
  /summary COMPANY     — generate investment summary
  /compare C1 C2       — side-by-side company comparison
  /watch TICKER        — add ticker to watchlist
  /unwatch TICKER      — remove ticker from watchlist
  /watchlist           — show your watchlist
  /digest              — generate digest for your watchlist now
  /clear               — clear conversation memory
  Any text             — answered by the agent
"""
import logging
import os

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

import src.agent as agent_module
import src.memory as mem
from src.retriever import list_companies
from src.report import generate_summary
from src.compare import compare_companies
from src.edgar import fetch_and_ingest
from src.watchlist import add_ticker, remove_ticker, get_watchlist, get_all_watchlists
from src.digest import generate_digest

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

MAX_MESSAGE_LENGTH = 4096  # Telegram limit


def _split_message(text: str) -> list[str]:
    """Split long text into Telegram-safe chunks."""
    parts = []
    while len(text) > MAX_MESSAGE_LENGTH:
        split_at = text.rfind("\n", 0, MAX_MESSAGE_LENGTH)
        if split_at == -1:
            split_at = MAX_MESSAGE_LENGTH
        parts.append(text[:split_at])
        text = text[split_at:].lstrip()
    parts.append(text)
    return parts


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (
        "👋 *Financial Research Agent*\n\n"
        "I answer questions about indexed financial documents (10-K, earnings reports).\n\n"
        "*Commands:*\n"
        "• `/companies` — list indexed companies\n"
        "• `/fetch AAPL 2024` — auto-download 10-K from SEC EDGAR\n"
        "• `/summary Apple` — investment summary\n"
        "• `/compare Apple Microsoft` — side-by-side comparison\n"
        "• `/watch AAPL` — add to your watchlist\n"
        "• `/unwatch AAPL` — remove from watchlist\n"
        "• `/watchlist` — show your watchlist\n"
        "• `/digest` — generate weekly digest now\n"
        "• `/clear` — clear your conversation history\n\n"
        "Just type any question and I'll answer using your documents."
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_companies(update: Update, context: ContextTypes.DEFAULT_TYPE):
    try:
        companies = list_companies()
    except Exception as e:
        await update.message.reply_text(f"Error fetching companies: {e}")
        return

    if not companies:
        await update.message.reply_text(
            "No companies indexed yet. Add PDFs to `/docs/reports/` and run `ingest.py`."
        )
        return

    lines = "\n".join(f"• {c}" for c in companies)
    await update.message.reply_text(f"*Indexed companies:*\n{lines}", parse_mode="Markdown")


async def cmd_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if not args:
        await update.message.reply_text("Usage: `/summary COMPANY_NAME`", parse_mode="Markdown")
        return

    company = " ".join(args)
    await update.message.reply_text(f"Generating summary for *{company}*...", parse_mode="Markdown")

    try:
        summary = generate_summary(company)
    except Exception as e:
        logger.exception("Error generating summary")
        await update.message.reply_text(f"Error generating summary: {e}")
        return

    for part in _split_message(summary):
        await update.message.reply_text(part, parse_mode="Markdown")


async def cmd_fetch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if len(args) < 2:
        await update.message.reply_text(
            "Usage: /fetch TICKER YEAR\nExample: /fetch AAPL 2024"
        )
        return

    ticker = args[0].upper()
    try:
        year = int(args[1])
    except ValueError:
        await update.message.reply_text("Year must be a number. Example: /fetch AAPL 2024")
        return

    await update.message.reply_text(
        f"Fetching {ticker} 10-K {year} from SEC EDGAR...\nThis may take 30-60 seconds."
    )

    try:
        result = fetch_and_ingest(ticker, year)
    except Exception as e:
        logger.exception("EDGAR fetch error")
        await update.message.reply_text(f"Error: {e}")
        return

    await update.message.reply_text(result)


async def cmd_compare(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if len(args) < 2:
        await update.message.reply_text("Usage: /compare COMPANY1 COMPANY2\nExample: /compare Apple Microsoft")
        return

    if "vs" in [a.lower() for a in args]:
        idx = [a.lower() for a in args].index("vs")
        company_a = " ".join(args[:idx])
        company_b = " ".join(args[idx + 1:])
    elif len(args) == 2:
        company_a, company_b = args[0], args[1]
    else:
        mid = len(args) // 2
        company_a = " ".join(args[:mid])
        company_b = " ".join(args[mid:])

    await update.message.reply_text(f"Comparing {company_a} vs {company_b}...")

    try:
        result = compare_companies(company_a, company_b)
    except Exception as e:
        logger.exception("Error generating comparison")
        await update.message.reply_text(f"Error: {e}")
        return

    for part in _split_message(result):
        await update.message.reply_text(part)


async def cmd_watch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if not args:
        await update.message.reply_text("Usage: /watch TICKER\nExample: /watch AAPL")
        return

    user_id = str(update.effective_user.id)
    ticker = args[0].upper()
    add_ticker(user_id, ticker)
    await update.message.reply_text(f"{ticker} added to your watchlist.")


async def cmd_unwatch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if not args:
        await update.message.reply_text("Usage: /unwatch TICKER\nExample: /unwatch AAPL")
        return

    user_id = str(update.effective_user.id)
    ticker = args[0].upper()
    removed = remove_ticker(user_id, ticker)
    if removed:
        await update.message.reply_text(f"{ticker} removed from your watchlist.")
    else:
        await update.message.reply_text(f"{ticker} was not in your watchlist.")


async def cmd_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_user.id)
    tickers = get_watchlist(user_id)

    if not tickers:
        await update.message.reply_text(
            "Your watchlist is empty. Use /watch TICKER to add companies."
        )
        return

    lines = "\n".join(f"• {t}" for t in tickers)
    await update.message.reply_text(f"*Your watchlist:*\n{lines}", parse_mode="Markdown")


async def cmd_digest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_user.id)
    tickers = get_watchlist(user_id)

    if not tickers:
        await update.message.reply_text(
            "Your watchlist is empty. Use /watch TICKER to add companies first."
        )
        return

    await update.message.reply_text(
        f"Generating digest for {', '.join(tickers)}... This may take a moment."
    )

    try:
        digest = generate_digest(tickers)
    except Exception as e:
        logger.exception("Error generating digest")
        await update.message.reply_text(f"Error generating digest: {e}")
        return

    for part in _split_message(digest):
        await update.message.reply_text(part)


async def cmd_clear(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_user.id)
    mem.clear_history(user_id)
    await update.message.reply_text("Your conversation history has been cleared.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_user.id)
    question = update.message.text.strip()

    if not question:
        return

    # Send a typing indicator
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action="typing"
    )

    try:
        reply = agent_module.answer(question, user_id)
    except Exception as e:
        logger.exception("Agent error")
        reply = f"Sorry, something went wrong: {e}"

    for part in _split_message(reply):
        await update.message.reply_text(part)


# ---------------------------------------------------------------------------
# Weekly digest scheduler
# ---------------------------------------------------------------------------

async def _send_weekly_digests(context):
    """APScheduler job: send digest to every user that has a watchlist."""
    all_watchlists = get_all_watchlists()
    if not all_watchlists:
        return

    for user_id, tickers in all_watchlists.items():
        try:
            digest = generate_digest(tickers)
            for part in _split_message(digest):
                await context.bot.send_message(chat_id=user_id, text=part)
        except Exception as e:
            logger.warning("Failed to send digest to %s: %s", user_id, e)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN not set in .env")

    mem.init_db()

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("companies", cmd_companies))
    app.add_handler(CommandHandler("fetch", cmd_fetch))
    app.add_handler(CommandHandler("summary", cmd_summary))
    app.add_handler(CommandHandler("compare", cmd_compare))
    app.add_handler(CommandHandler("watch", cmd_watch))
    app.add_handler(CommandHandler("unwatch", cmd_unwatch))
    app.add_handler(CommandHandler("watchlist", cmd_watchlist))
    app.add_handler(CommandHandler("digest", cmd_digest))
    app.add_handler(CommandHandler("clear", cmd_clear))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Schedule weekly digest every Monday at 09:00 UTC
    job_queue = app.job_queue
    job_queue.run_daily(
        _send_weekly_digests,
        time=__import__("datetime").time(hour=9, minute=0),
        days=(0,),  # 0 = Monday
    )

    logger.info("Bot started. Polling...")
    app.run_polling()


if __name__ == "__main__":
    main()
