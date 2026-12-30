from setuptools import setup

setup(
    name="tool_nodes", version="0.1.0", packages=["tool_nodes"],
    data_files=[("share/ament_index/resource_index/packages", ["resource/tool_nodes"]),
                ("share/tool_nodes", ["package.xml"]),
                ("share/tool_nodes/launch", ["launch/tool_helper.launch.py"])],
    install_requires=["setuptools"], maintainer="Ali Ahmadi", maintainer_email="noreply@example.com",
    description="Hand tracker, intent and planner nodes", license="MIT",
    entry_points={"console_scripts": ["hand_tracker = tool_nodes.hand_tracker:main", "intent = tool_nodes.intent:main",
                                      "planner = tool_nodes.planner:main"]},
)
