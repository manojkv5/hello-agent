import redis

client = redis.Redis(
    host="localhost",
    port=6379,
    decode_responses=True
)

# Test connection
print("Connection:", client.ping())

# Store a value
client.set("hello-agent:test", "Hello from Python")

# Retrieve a value
result = client.get("hello-agent:test")

print("Retrieved:", result)