import sys
import unittest
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import identity
from app.services.service import (
    AWS_REGION,
    CONVERSATIONS_TABLE,
    USER_ID,
    ConversationNotFound,
    delete_conversation,
    dynamodb,
)

CHECKPOINTS_TABLE = "hello-agent-checkpoints"
OTHER_USER_ID = "hello-agent-delete-isolation"


class LiveConversationDeleteTests(unittest.TestCase):
    def setUp(self):
        self.thread_id = f"delete-test-{uuid.uuid4()}"
        self.conversations = dynamodb.Table(CONVERSATIONS_TABLE)
        self.checkpoints = dynamodb.Table(CHECKPOINTS_TABLE)
        self.other_pk = f"USER#{OTHER_USER_ID}"
        self.user_pk = f"USER#{USER_ID}"
        self.conv_sk = f"CONV#{self.thread_id}"
        self.checkpoint_pk = f"CHECKPOINT_{self.thread_id}"
        self.checkpoint_sk = f"#{self.thread_id}-cp1"

        self.conversations.put_item(
            Item={
                "PK": self.user_pk,
                "SK": self.conv_sk,
                "thread_id": self.thread_id,
                "title": "delete-test current user",
                "last_activity": "2026-01-01T00:00:00+00:00",
            }
        )
        self.conversations.put_item(
            Item={
                "PK": self.other_pk,
                "SK": self.conv_sk,
                "thread_id": self.thread_id,
                "title": "delete-test other user",
                "last_activity": "2026-01-01T00:00:00+00:00",
            }
        )
        self.checkpoints.put_item(
            Item={
                "PK": self.checkpoint_pk,
                "SK": self.checkpoint_sk,
            }
        )

    def tearDown(self):
        self.conversations.delete_item(Key={"PK": self.user_pk, "SK": self.conv_sk})
        self.conversations.delete_item(Key={"PK": self.other_pk, "SK": self.conv_sk})
        self.checkpoints.delete_item(
            Key={"PK": self.checkpoint_pk, "SK": self.checkpoint_sk}
        )

    def test_delete_cleans_current_user_and_checkpoints_not_other_user(self):
        with identity.use_user(
            {"user_id": USER_ID, "full_name": USER_ID, "role": "EMPLOYEE"}
        ):
            delete_conversation(self.thread_id)

        current = self.conversations.get_item(
            Key={"PK": self.user_pk, "SK": self.conv_sk}
        )
        other = self.conversations.get_item(
            Key={"PK": self.other_pk, "SK": self.conv_sk}
        )
        checkpoint = self.checkpoints.get_item(
            Key={"PK": self.checkpoint_pk, "SK": self.checkpoint_sk}
        )

        self.assertNotIn("Item", current)
        self.assertIn("Item", other)
        self.assertEqual(other["Item"]["title"], "delete-test other user")
        self.assertNotIn("Item", checkpoint)

        with self.assertRaises(ConversationNotFound):
            with identity.use_user(
                {"user_id": USER_ID, "full_name": USER_ID, "role": "EMPLOYEE"}
            ):
                delete_conversation(self.thread_id)


if __name__ == "__main__":
    unittest.main()
