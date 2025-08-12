import boto3
import json
import os
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from botocore.exceptions import ClientError
from dotenv import load_dotenv

from src.models.chat_history import Conversation
from src.utils.logging import get_logger

# Load environment variables
load_dotenv("config/.env")

logger = get_logger(__name__)


class DynamoDBService:
    """Simple service for storing conversations in DynamoDB."""
    
    def __init__(self):
        """Initialize DynamoDB service with lazy connection."""
        self.dynamodb = None
        self.table = None
        self.table_name = os.getenv("CHAT_HISTORY_TABLE", "chat_history")

        self._initialize_connection()
        # Add this line:
        if self.is_connected():
            self.ensure_table_exists()

    def _initialize_connection(self):
        """Initialize DynamoDB connection."""
        try:
            endpoint_url = os.getenv("DYNAMODB_ENDPOINT_URL")
            region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
            
            # Create DynamoDB resource
            self.dynamodb = boto3.resource(
                'dynamodb',
                endpoint_url=endpoint_url,
                region_name=region,
                aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "dummy"),
                aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "dummy")
            )
            
            # Test the connection
            list(self.dynamodb.tables.all())
            logger.info(f"Successfully connected to DynamoDB at {endpoint_url}")
            
        except Exception as e:
            logger.error(f"Failed to connect to DynamoDB: {e}")
            self.dynamodb = None

    def is_connected(self) -> bool:
        """Check if DynamoDB connection is established."""
        return self.dynamodb is not None
    
    def ensure_table_exists(self):
        """Ensure the DynamoDB table exists (synchronous version)."""
        if not self.is_connected():
            raise Exception("DynamoDB connection not established")
        
        try:
            # Try to get the table
            self.table = self.dynamodb.Table(self.table_name)
            self.table.load()  # This will raise an exception if table doesn't exist
            logger.info(f"Table {self.table_name} already exists")
            
        except ClientError as e:
            if e.response['Error']['Code'] == 'ResourceNotFoundException':
                # Create the table
                logger.info(f"Creating table {self.table_name}")
                self._create_table()
            else:
                raise e
        except Exception as e:
            logger.error(f"Failed to ensure table exists: {e}")
            self.table = None
    
    def _create_table(self):
        """Create the DynamoDB table."""
        if not self.is_connected():
            raise Exception("DynamoDB connection not established")
            
        table = self.dynamodb.create_table(
            TableName=self.table_name,
            KeySchema=[
                {
                    'AttributeName': 'conversation_id',  # Changed from session_id
                    'KeyType': 'HASH'
                }
            ],
            AttributeDefinitions=[
                {
                    'AttributeName': 'conversation_id',  # Changed from session_id
                    'AttributeType': 'S'
                }
            ],
            BillingMode='PAY_PER_REQUEST'
        )
    
        # Wait for table to be created
        table.wait_until_exists()
        self.table = table
        logger.info(f"Created table {self.table_name}")
    
    def save_conversation(self, conversation: Conversation) -> bool:
        """Save a complete conversation to DynamoDB."""
        try:
            
            # Convert messages to serializable format
            serialized_messages = []
            for msg in conversation.messages:
                serialized_msg = {
                    'role': msg.role.value,
                    'content': msg.content,
                    'timestamp': msg.timestamp.isoformat()
                }
                serialized_messages.append(serialized_msg)
            
            # Convert conversation to DynamoDB item
            item = {
                'conversation_id': conversation.conversation_id,
                'user_id': conversation.user_id,
                'messages': json.dumps(serialized_messages),
                'created_at': conversation.created_at.isoformat(),
                'ended_at': conversation.ended_at.isoformat(),
                'message_count': len(conversation.messages),
                'metadata': json.dumps(conversation.metadata) if conversation.metadata else None,
                'ttl': int((datetime.utcnow() + timedelta(days=90)).timestamp())  # 90-day TTL
            }
            
            # Remove None values
            item = {k: v for k, v in item.items() if v is not None}
            
            self.table.put_item(Item=item)
            logger.info(f"Saved conversation {conversation.conversation_id} with {len(conversation.messages)} messages")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save conversation to DynamoDB: {e}")
            return False
    
    def get_conversation(self, conversation_id: str) -> Optional[Conversation]:
        """Retrieve a conversation by ID (optional, for future use)."""
        try:
            
            response = self.table.get_item(
                Key={'conversation_id': conversation_id}
            )
            
            item = response.get('Item')
            if not item:
                return None
            
            # Parse messages
            messages_data = json.loads(item['messages'])
            
            # Parse metadata if it exists
            metadata = None
            if item.get('metadata'):
                metadata = json.loads(item['metadata'])
            
            conversation = Conversation(
                conversation_id=item['conversation_id'],
                user_id=item.get('user_id'),
                messages=[],  # Will be populated from messages_data
                created_at=datetime.fromisoformat(item['created_at']),
                ended_at=datetime.fromisoformat(item['ended_at']),
                metadata=metadata
            )
            
            # Convert messages back to Message objects
            from src.models.chat_history import Message, MessageRole
            for msg_data in messages_data:
                message = Message(
                    role=MessageRole(msg_data['role']),
                    content=msg_data['content'],
                    timestamp=datetime.fromisoformat(msg_data['timestamp'])
                )
                conversation.messages.append(message)
            
            return conversation
            
        except Exception as e:
            logger.error(f"Failed to retrieve conversation {conversation_id}: {e}")
            return None
    
    def health_check(self) -> bool:
        """Check if DynamoDB service is healthy."""
        try:
            # Try to describe the table
            self.table.load()
            return True
        except Exception as e:
            logger.error(f"DynamoDB health check failed: {e}")
            return False


# Global instance - lazy initialization
try:
    use_dynamodb = os.getenv("USE_DYNAMODB", "true").lower() == "true"
    dynamodb_service = DynamoDBService() if use_dynamodb else None
except Exception as e:
    logger.error(f"Failed to create DynamoDB service instance: {e}")
    dynamodb_service = None
