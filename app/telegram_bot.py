"""Telegram bot: send a fish photo, get the most likely classes and similar fish."""
import asyncio
import logging
import os
from io import BytesIO

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import FSInputFile, InputMediaPhoto, Message
from PIL import Image, UnidentifiedImageError

from fishfinder.core.predictor import DEFAULT_INDEX, FishPredictor
from fishfinder.utils.paths import INAT_RAW_DIR

dp = Dispatcher()
gpu_lock = asyncio.Lock()  # one photo at a time on the GPU


@dp.message(CommandStart())
async def start(message: Message) -> None:
    await message.answer("Send me a photo of a freshwater fish and I will try to identify it.")


@dp.message(F.photo | F.document.mime_type.startswith("image/"))
async def identify(message: Message, bot: Bot, predictor: FishPredictor) -> None:
    # A compressed photo comes in several sizes (the last is the largest);
    # an image sent "as a file" arrives as a document.
    source = message.photo[-1] if message.photo else message.document
    try:
        buffer = BytesIO()
        await bot.download(source, destination=buffer)
        image = Image.open(buffer)
        async with gpu_lock:
            # The model call is blocking, so run it in a thread to keep the bot responsive.
            result = await asyncio.to_thread(predictor.predict, image)
    except (UnidentifiedImageError, OSError):
        await message.answer("I could not read this image. Please send a JPG or PNG photo.")
        return

    lines = []
    if not result["confident"]:
        lines.append("⚠️ I am not sure about this photo. Try a closer, sharper shot of the whole fish.\n")
    lines.append("Most likely (share of votes of similar photos):")
    lines += [f"• {p['name_ru']} ({p['name_en']}): {p['probability']:.0%}"
              for p in result["predictions"] if p["probability"] > 0]
    await message.reply("\n".join(lines))

    album = [
        InputMediaPhoto(
            media=FSInputFile(INAT_RAW_DIR / s["local_path"]),
            caption=(f"{s['name_ru']}, similarity {s['similarity']:.2f}\n"
                     f"{s['attribution']}\n{s['observation_url']}")[:1024],
        )
        for s in result["similar"]
    ]
    await message.answer_media_group(album)


@dp.message()
async def fallback(message: Message) -> None:
    await message.answer("Please send a photo of a fish.")


async def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Set the TELEGRAM_BOT_TOKEN environment variable first.")
    predictor = FishPredictor(DEFAULT_INDEX)  # load the model once, before polling starts
    await dp.start_polling(Bot(token), predictor=predictor)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())