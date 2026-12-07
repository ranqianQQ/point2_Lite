class Solution {
    public int minSubArrayLen(int target, int[] nums) {
        int ans = Integer.MAX_VALUE;
        int sum = 0;

        int l=0, r=0;
        int n=nums.length;
        for (;r<n;r++) { // 探
            sum += nums[r];
            while (sum >=target) {  // r停止 l探
                ans = Math.min(r-l+1, ans);
                sum -= nums[l];
                l++;
            }          
        }
        return ans == Integer.MAX_VALUE ? 0 : ans;
    }
}
// 对于r的for 每次都要扩充窗口 不仅仅 sum<target需要 r++后第一件事就是扩充窗口