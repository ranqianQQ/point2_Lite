import java.util.*;

class Solution {
    public boolean wordBreak(String s, List<String> wordDict) {
        // dp[i] 表示第i个结尾的子字符串能不能
        HashSet hs = new HashSet<String>(wordDict);
        boolean[] dp = new boolean[s.length()+1];
        dp[0]=true;
        for (int i=1; i<=s.length(); i++) {
            for (int j=i+1; j<=s.length();j++) {
                if (dp[i] && hs.contains(s.substring(i,j+1))) {
                    dp[j]=true;
                }
            }
        }
        return dp[s.length()];
    }
}