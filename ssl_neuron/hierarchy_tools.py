import numpy as np

def get_graph_hierarchy(n, m):
    global_edges=[(0, i) for i in range(1,n+1)]
    global_layers=[np.array([0])]
    for M in range(m-1): 
        global_layers.append(np.arange((1-n**(M+1))//(1-n),(1-n**(M+2))//(1-n),1))
        for i in range((1-n**(M))//(1-n),(1-n**(M+1))//(1-n)):
            for j in range(n):
                global_edges.append((i, (1-n**(M+2))//(1-n)  +  n*(i-(1-n**(M+1))//(1-n)) +j)  )   
    return global_layers, global_edges
def get_graph_neighs(n, m):
    children={}
    children[0]=[i for i in range(1,n+1)]
    for M in range(m-2): 
        for i in range((1-n**(M+1))//(1-n),(1-n**(M+2))//(1-n)):
            
            children[i]=[((1-n**(M+2))//(1-n)  +  n*(i-(1-n**(M+1))//(1-n)) +j) for j in range(n) ]
    return children
def get_all_children(n,m, k):
    children=get_graph_neighs(n,m)
    all_children=[]
    curr_level=[k]
    has_next_level=True
    while has_next_level:
        try:
            next_level=[]
            for i in curr_level:
                all_children+=children[i]
                next_level+=children[i]
            curr_level=next_level
        except Exception:
            has_next_level=False
    return all_children
def get_random_branch(n,m,k):
    children=get_graph_neighs(n,m)
    all_children=[]
    curr_level=k
    has_next_level=True
    while has_next_level:
        try:
            new_child=np.random.choice(children[curr_level])
            all_children+=[new_child]       
            curr_level=new_child
        except Exception:
            has_next_level=False
    return all_children
def get_color_and_shape(num , n,m):
    arr=np.empty((n,n, num))
    
    
    for i in range(n):
        for j in range(n):
            arr[i,j]=np.random.choice(get_all_children(n,m+1,n+1+n*i+j)[(1-n**(m-2))//(1-n):],num)
            
    return arr.astype(np.int_)
def get_all_children(idx, edges):
    children=[]
    for edge in edges:
        if edge[0]==idx:
            children.append(edge[1])
            children=children+get_all_children(edge[1], edges)
    return children
