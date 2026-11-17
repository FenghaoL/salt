"""Check actual open-loop scheduling, termination, and horizon truncation."""
import unittest
import numpy as np
from eval_minivla_simpler import rollout, make_environment


class FakePolicy:
    def __init__(self):
        self.calls=0
    def predict(self,image,instruction):
        self.calls+=1
        actions=np.zeros((8,7))
        actions[:,0]=np.arange(8)+(self.calls-1)*8
        return actions,list(range(7)),0


class FakeEnv:
    def __init__(self,end_at=None,success=False):
        self.unwrapped=self
        self.actions=[]
        self.end_at=end_at
        self.success=success
    def get_language_instruction(self):
        return 'put object on plate'
    def step(self,action):
        self.actions.append(action.copy())
        ended=len(self.actions)==self.end_at
        return len(self.actions),0,ended,False,{'success':ended and self.success}


class ProtocolTests(unittest.TestCase):
    def test_registered_time_limit_is_overridden(self):
        import gymnasium as gym
        from gymnasium import spaces
        import uuid
        class CountingEnv(gym.Env):
            def __init__(self,**kwargs):
                self.observation_space=spaces.Discrete(1000)
                self.action_space=spaces.Discrete(1)
            def reset(self,seed=None,options=None):
                super().reset(seed=seed); self.count=0
                return 0,{}
            def step(self,action):
                self.count+=1
                return self.count,0,False,False,{}
        name='EvalHorizon'+uuid.uuid4().hex+'-v0'
        gym.register(name,entry_point=CountingEnv,max_episode_steps=60)
        env=make_environment(lambda task,**kw: gym.make(name,**kw),'test',{},150)
        try:
            env.reset()
            for i in range(150):
                _,_,_,truncated,_=env.step(0)
                self.assertEqual(truncated,i==149)
        finally:
            env.close()
            del gym.envs.registry[name]

    def test_execute_eight_distinct_actions_before_replanning(self):
        env,policy=FakeEnv(),FakePolicy()
        result=rollout(env,policy,0,lambda env,obs:obs,16)
        self.assertEqual(policy.calls,2)
        self.assertEqual([int(a[0]) for a in env.actions],list(range(16)))
        self.assertEqual([a['chunk_step'] for a in result[4]],list(range(8))*2)

    def test_early_success_stops_inside_chunk(self):
        env,policy=FakeEnv(end_at=3,success=True),FakePolicy()
        result=rollout(env,policy,0,lambda env,obs:obs,16)
        self.assertTrue(result[0])
        self.assertEqual((result[1],policy.calls),(3,1))

    def test_termination_does_not_imply_success(self):
        env,policy=FakeEnv(end_at=3,success=False),FakePolicy()
        result=rollout(env,policy,0,lambda env,obs:obs,16)
        self.assertFalse(result[0])
        self.assertEqual(result[1],3)

    def test_final_chunk_obeys_episode_step_cap(self):
        env,policy=FakeEnv(),FakePolicy()
        result=rollout(env,policy,0,lambda env,obs:obs,10)
        self.assertEqual((result[1],policy.calls),(10,2))
        self.assertEqual([int(a[0]) for a in env.actions],list(range(10)))


if __name__=='__main__':
    unittest.main()
