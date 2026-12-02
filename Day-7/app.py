import uuid
from langgraph.types import Command
from graph import graph


def main():
    print("\nCAMPUSKART — AI Stationery Order Assistant")
    print("Describe a stationery order. Type 'quit' to exit.")
    while True:
        message = input("\nCustomer: ").strip()
        if message.lower() in {"quit", "exit"}:
            print("CampusKart: Thank you for visiting CampusKart!")
            break
        if not message:
            print("CampusKart: Please enter your stationery order requirements.")
            continue

        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        try:
            result = graph.invoke({"message": message}, config)
            if "__interrupt__" in result:
                approval = result["__interrupt__"][0].value
                order = approval["order"]
                print("\nSHOP OWNER REVIEW")
                print(f"Customer       : {order['customer_name']}")
                print(f"Contact        : {order['contact']}")
                print(f"Items          : {order['items']}")
                print(f"Quantities     : {order['quantities']}")
                print(f"Estimated total: Rs. {order['estimated_total']:,.2f}")
                print(f"Fulfilment     : {order['fulfilment_method']}")
                print(f"Notes          : {order['notes']}")
                answer = input("Approve this order request? (yes/no): ").strip().lower()
                result = graph.invoke(Command(resume=answer), config)

            print("\nCampusKart:", result.get("reply", "The request has been processed."))
        except Exception as exc:
            print("\nCampusKart: I couldn't prepare this order request.")
            print("Please include customer name, contact, items, quantities and fulfilment preference.")
            print("Technical detail:", exc)


if __name__ == "__main__":
    main()
