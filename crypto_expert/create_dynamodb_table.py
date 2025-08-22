#!/usr/bin/env python3
"""手动创建DynamoDB表"""

import boto3
import json
from botocore.exceptions import ClientError

def create_chat_history_table():
    """创建聊天历史表"""
    print("🔧 创建聊天历史表...")
    
    try:
        # 连接到本地DynamoDB
        dynamodb = boto3.resource(
            'dynamodb',
            endpoint_url='http://localhost:8002',
            region_name='us-east-1',
            aws_access_key_id='fake',
            aws_secret_access_key='fake'
        )
        
        # 创建表
        table = dynamodb.create_table(
            TableName='chat_history',
            KeySchema=[
                {
                    'AttributeName': 'conversation_id',
                    'KeyType': 'HASH'
                }
            ],
            AttributeDefinitions=[
                {
                    'AttributeName': 'conversation_id',
                    'AttributeType': 'S'
                }
            ],
            BillingMode='PAY_PER_REQUEST'
        )
        
        # 等待表创建完成
        table.wait_until_exists()
        
        print("✅ 表 'chat_history' 创建成功")
        
        # 验证表存在
        client = boto3.client(
            'dynamodb',
            endpoint_url='http://localhost:8002',
            region_name='us-east-1',
            aws_access_key_id='fake',
            aws_secret_access_key='fake'
        )
        
        tables = client.list_tables()
        print(f"📋 现有表: {tables['TableNames']}")
        
    except ClientError as e:
        if e.response['Error']['Code'] == 'ResourceInUseException':
            print("✅ 表已存在")
        else:
            print(f"❌ 创建表失败: {e}")
    except Exception as e:
        print(f"❌ 连接失败: {e}")

if __name__ == "__main__":
    create_chat_history_table()
