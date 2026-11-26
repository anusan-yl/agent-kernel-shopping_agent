from agentkernel.secret import SecretManager


def main():

    manager = SecretManager.current()

    value = manager.get("TEST_SECRET")

    if value == "shopping-agent-test-value":
        print("SSM secret retrieved successfully!")
    else:
        print("Unexpected secret value")


if __name__ == "__main__":
    main()
