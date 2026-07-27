def excute(template, data):
    namespace = {}

    exec(data+template, namespace)

    return print(namespace["answer"])


template = code = """
answer = x+y
"""
data="""
x=3
y=5
"""
print(excute(template, data))