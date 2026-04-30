from orchestrator_graph import run_pipeline_streaming
import json

story_corpus = """
Harry Potter is an 11-year-old boy who discovers he is a wizard.
He was raised by his aunt and uncle who treated him poorly.
Harry enrolls at Hogwarts where he befriends Ron Weasley and Hermione Granger.
The headmaster is Albus Dumbledore. Professor Snape seems to hate Harry.
Magic requires a wand. Wandless magic does not exist.
Dark magic is forbidden. Hogwarts is protected by powerful enchantments.
A three-headed dog guards a trapdoor. The trio suspects Snape of stealing something.
"""

new_idea = "Without his wand, Harry used Avada Kedavra on the Death Eater"

for event in run_pipeline_streaming(story_corpus, new_idea):
    print(f"[{event['type']}]", end=" ")
    if event["type"] == "status":
        print(event["message"])
    elif event["type"] == "complete":
        print("\n========== FINAL REPORT ==========")
        print(event["data"]["final_report"])
        print("\n========== TOKEN STATS ==========")
        print(json.dumps(event["data"]["token_stats"], indent=2))
        print("\n========== AUDIT TRAIL ==========")
        for entry in event["data"]["audit_trail"]:
            print(f"  {entry['stage']}: {entry['duration_s']}s")
    else:
        print(f"(data received)")