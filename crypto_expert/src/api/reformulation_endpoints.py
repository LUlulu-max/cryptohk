"""
Flask API端点 - 通用重构系统集成
Flask API Endpoints - Universal Reformulation System Integration

将通用重构系统集成到现有的Flask API中
"""
from flask import Flask, request, jsonify
from dataclasses import asdict
import logging
import sys
import os

# 添加路径支持
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from api.production_reformulation_api import production_reformulation_api

logger = logging.getLogger(__name__)

def register_reformulation_routes(app: Flask):
    """注册重构相关的API路由"""
    
    @app.route('/api/reformulation/process', methods=['POST'])
    def process_query():
        """
        处理单个查询的重构请求
        
        请求格式:
        {
            "query": "用户查询",
            "conversation_id": "对话ID",
            "context": [
                {"role": "user", "content": "历史消息"},
                {"role": "assistant", "content": "助手回复"}
            ],
            "force_reformulation": false
        }
        """
        try:
            data = request.get_json()
            
            if not data or 'query' not in data:
                return jsonify({
                    'error': 'Missing required field: query',
                    'code': 'MISSING_QUERY'
                }), 400
            
            query = data['query']
            conversation_id = data.get('conversation_id', 'default')
            context_messages = data.get('context', [])
            force_reformulation = data.get('force_reformulation', False)
            
            # 处理重构请求
            response = production_reformulation_api.process_query(
                query=query,
                conversation_id=conversation_id,
                context_messages=context_messages,
                force_reformulation=force_reformulation
            )
            
            return jsonify({
                'success': True,
                'data': asdict(response)
            })
            
        except Exception as e:
            logger.error(f"Error in process_query: {e}")
            return jsonify({
                'error': str(e),
                'code': 'PROCESSING_ERROR'
            }), 500
    
    @app.route('/api/reformulation/batch', methods=['POST'])
    def batch_process():
        """
        批量处理多个查询
        
        请求格式:
        {
            "queries": [
                {
                    "query": "查询1",
                    "conversation_id": "对话ID1",
                    "context": [],
                    "force_reformulation": false
                },
                ...
            ]
        }
        """
        try:
            data = request.get_json()
            
            if not data or 'queries' not in data:
                return jsonify({
                    'error': 'Missing required field: queries',
                    'code': 'MISSING_QUERIES'
                }), 400
            
            queries = data['queries']
            
            if not isinstance(queries, list):
                return jsonify({
                    'error': 'queries must be a list',
                    'code': 'INVALID_QUERIES_FORMAT'
                }), 400
            
            # 批量处理
            responses = production_reformulation_api.batch_process(queries)
            
            return jsonify({
                'success': True,
                'data': {
                    'results': [asdict(resp) for resp in responses],
                    'total_processed': len(responses)
                }
            })
            
        except Exception as e:
            logger.error(f"Error in batch_process: {e}")
            return jsonify({
                'error': str(e),
                'code': 'BATCH_PROCESSING_ERROR'
            }), 500
    
    @app.route('/api/reformulation/conversation/<conversation_id>/context', methods=['POST'])
    def add_conversation_context(conversation_id):
        """
        为对话添加上下文
        
        请求格式:
        {
            "messages": [
                {"role": "user", "content": "用户消息"},
                {"role": "assistant", "content": "助手回复"}
            ]
        }
        """
        try:
            data = request.get_json()
            
            if not data or 'messages' not in data:
                return jsonify({
                    'error': 'Missing required field: messages',
                    'code': 'MISSING_MESSAGES'
                }), 400
            
            messages = data['messages']
            
            success = production_reformulation_api.add_conversation_context(
                conversation_id=conversation_id,
                messages=messages
            )
            
            return jsonify({
                'success': success,
                'conversation_id': conversation_id,
                'messages_added': len(messages)
            })
            
        except Exception as e:
            logger.error(f"Error in add_conversation_context: {e}")
            return jsonify({
                'error': str(e),
                'code': 'CONTEXT_ERROR'
            }), 500
    
    @app.route('/api/reformulation/conversation/<conversation_id>/summary', methods=['GET'])
    def get_conversation_summary(conversation_id):
        """获取对话摘要"""
        try:
            summary = production_reformulation_api.get_conversation_summary(conversation_id)
            
            return jsonify({
                'success': True,
                'data': summary
            })
            
        except Exception as e:
            logger.error(f"Error in get_conversation_summary: {e}")
            return jsonify({
                'error': str(e),
                'code': 'SUMMARY_ERROR'
            }), 500
    
    @app.route('/api/reformulation/statistics', methods=['GET'])
    def get_statistics():
        """获取系统统计信息"""
        try:
            stats = production_reformulation_api.get_statistics()
            
            return jsonify({
                'success': True,
                'data': stats
            })
            
        except Exception as e:
            logger.error(f"Error in get_statistics: {e}")
            return jsonify({
                'error': str(e),
                'code': 'STATISTICS_ERROR'
            }), 500
    
    @app.route('/api/reformulation/health', methods=['GET'])
    def health_check():
        """系统健康检查"""
        try:
            health_status = production_reformulation_api.health_check()
            
            status_code = 200 if health_status['status'] == 'healthy' else 503
            
            return jsonify({
                'success': health_status['status'] == 'healthy',
                'data': health_status
            }), status_code
            
        except Exception as e:
            logger.error(f"Error in health_check: {e}")
            return jsonify({
                'success': False,
                'error': str(e),
                'code': 'HEALTH_CHECK_ERROR'
            }), 503
    
    @app.route('/api/reformulation/simple', methods=['POST'])
    def simple_reformulation():
        """
        简化的重构接口
        
        请求格式:
        {
            "query": "用户查询",
            "conversation_id": "对话ID" (可选)
        }
        
        响应格式:
        {
            "original": "原始查询",
            "reformulated": "重构查询或null",
            "needs_reformulation": true/false
        }
        """
        try:
            data = request.get_json()
            
            if not data or 'query' not in data:
                return jsonify({
                    'error': 'Missing required field: query',
                    'code': 'MISSING_QUERY'
                }), 400
            
            query = data['query']
            conversation_id = data.get('conversation_id', 'default')
            
            # 使用简化函数
            from api.production_reformulation_api import reformulate_query_simple, analyze_query_simple
            
            analysis = analyze_query_simple(query, conversation_id)
            reformulated = reformulate_query_simple(query, conversation_id) if analysis['needs_reformulation'] else None
            
            return jsonify({
                'success': True,
                'data': {
                    'original': query,
                    'reformulated': reformulated,
                    'needs_reformulation': analysis['needs_reformulation'],
                    'confidence': analysis['confidence'],
                    'entities': analysis['entities'],
                    'language': analysis['language'],
                    'processing_time_ms': analysis['processing_time']
                }
            })
            
        except Exception as e:
            logger.error(f"Error in simple_reformulation: {e}")
            return jsonify({
                'error': str(e),
                'code': 'SIMPLE_REFORMULATION_ERROR'
            }), 500

# 使用示例和测试
def create_test_app():
    """创建测试应用"""
    app = Flask(__name__)
    app.config['DEBUG'] = True
    
    register_reformulation_routes(app)
    
    @app.route('/')
    def index():
        return jsonify({
            'service': 'Universal Reformulation API',
            'version': '1.0.0',
            'endpoints': [
                '/api/reformulation/process',
                '/api/reformulation/batch',
                '/api/reformulation/conversation/<id>/context',
                '/api/reformulation/conversation/<id>/summary',
                '/api/reformulation/statistics',
                '/api/reformulation/health',
                '/api/reformulation/simple'
            ]
        })
    
    return app

if __name__ == '__main__':
    # 创建并运行测试应用
    app = create_test_app()
    print("🚀 启动通用重构API服务...")
    print("📊 可用端点:")
    print("   POST /api/reformulation/process - 处理单个查询")
    print("   POST /api/reformulation/batch - 批量处理")
    print("   POST /api/reformulation/simple - 简化接口")
    print("   GET  /api/reformulation/statistics - 系统统计")
    print("   GET  /api/reformulation/health - 健康检查")
    print("🌐 访问 http://localhost:5000 查看所有端点")
    
    app.run(host='0.0.0.0', port=5000, debug=True)
