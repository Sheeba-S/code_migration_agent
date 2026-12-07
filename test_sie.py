
import os
from dotenv import load_dotenv
from sie_sdk import SIEClient
from sie_sdk.types import Item

load_dotenv()

api_key = os.getenv("SIE_API_KEY")

if not api_key:
    raise ValueError("SIE_API_KEY missing in .env")

client = SIEClient(
    "https://api.superlinked.com",
    api_key=api_key
)

result = client.encode(
    "Snowflake/snowflake-arctic-embed-l-v2.0",
    [Item(text="Python HTTP exporter migration to Go")]
)

print("SIE connection successful!")
print("Embedding generated:", len(result[0]["dense"]))
print("First five values:", result[0]["dense"][:5])
