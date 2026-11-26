
import obsws_python as obs

HOST = "localhost"
PORT = 4455
PASSWORD = "hetikp"

try:
    client = obs.ReqClient(
        host=HOST,
        port=PORT,
        password=PASSWORD,
        timeout=5
    )

    version = client.get_version()

    print("Connected to OBS successfully!")
    print("OBS version:", version.obs_version)
    print("WebSocket version:", version.obs_web_socket_version)

except Exception as e:
    print("Connection failed:", e)

print("\nAvailable OBS inputs:")

inputs = client.get_input_list()

for item in inputs.inputs:
    print("-", item["inputName"], "|", item["inputKind"])