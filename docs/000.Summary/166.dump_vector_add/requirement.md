/home/zhoudka/work/code/triton/docs/000.Summary/tutorials/python/01-vector-add.py
参考: README.md:172-247的调试方法,并且在triton 源代码中添加调试代码
用本地python 利用cuda 执行01-vector-add.py , 并且生成日志到:/home/zhoudka/work/code/triton/docs/000.Summary/166.dump_vector_add 目录下.
1, summary-total.md : 包含所有用到的pipeline / pass / dialect 信息. 按照使用顺序,组合方法记录.
2, before_pipeline_??.md 进入某一个pipeline 前打印ir 信息和说明信息到这个文件.
3, after_pipeline_??.md 完成某一个pipeline后打印ir 信息和说明信息到这个文件.
4, 在ast_to_ttir前打印python ast 信息和说明信息到 before_ast_to_ttir.md