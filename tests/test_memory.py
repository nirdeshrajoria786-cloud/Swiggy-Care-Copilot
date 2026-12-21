import sys
import os
import tempfile
import unittest

sys.path.insert(
    0,
    os.path.abspath("src")
)

from memory import ConversationMemory


class TestConversationMemory(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        import memory

        self.original_memory_dir = memory.MEMORY_DIR
        memory.MEMORY_DIR = self.temp_dir.name

    def tearDown(self):
        import memory

        memory.MEMORY_DIR = self.original_memory_dir
        self.temp_dir.cleanup()

    def test_add_message(self):
        memory = ConversationMemory("test_001")

        memory.add_message("user", "Hello")

        self.assertEqual(len(memory.get_history()), 1)

    def test_message_persistence(self):
        memory = ConversationMemory("test_002")

        memory.add_message("user", "My order is late")

        new_memory = ConversationMemory("test_002")

        self.assertEqual(
            new_memory.get_history()[0]["content"],
            "My order is late"
        )

    def test_context_generation(self):
        memory = ConversationMemory("test_003")

        memory.add_message("user", "My order is late")

        context = memory.get_context()

        self.assertIn("My order is late", context)

    def test_clear_memory(self):
        memory = ConversationMemory("test_004")

        memory.add_message("user", "Hello")
        memory.clear_memory()

        self.assertEqual(len(memory.get_history()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
